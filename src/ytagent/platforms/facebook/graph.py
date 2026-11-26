"""Minimal, retrying Meta Graph API client for one Facebook Page.

* The Page access token lives in the :class:`~ytagent.secrets.SecretStore` under
  ``facebook_page_token_<page_id>`` (see :meth:`GraphClient.from_store`). It is sent in the
  ``Authorization: OAuth <token>`` header by default so it never appears in URLs or httpx's request logs.
* When ``YTAGENT_META_APP_SECRET`` is set, every call carries ``appsecret_proof`` (HMAC-SHA256 of the token),
  which Meta requires for apps with "Require App Secret" enabled.
* Graph error bodies (``{"error": {...}}``) become :class:`FacebookAPIError`. Transient and rate-limit errors
  (codes 1, 2, 4, 17, 32, 341, 613, ``is_transient: true``), HTTP 5xx and network errors are retried with
  exponential backoff + jitter. Auth errors (code 190, OAuthException) and permission errors are never retried.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import random
import time
from collections.abc import Callable, Iterator, Mapping
from typing import Any, Literal

import httpx

from ytagent.secrets import SecretStore

log = logging.getLogger(__name__)

GRAPH_HOST = "https://graph.facebook.com"
GRAPH_VIDEO_HOST = "https://graph-video.facebook.com"  # Meta's documented host for Page video uploads
RUPLOAD_HOST = "https://rupload.facebook.com"  # Reels / resumable byte uploads

#: Graph error codes Meta documents as temporary or throttling. Retried with backoff.
TRANSIENT_CODES = frozenset({1, 2, 4, 17, 32, 341, 613})
#: Never retried: the token is invalid/expired (190) or a permission is missing (10, 200-299).
AUTH_CODES = frozenset({190, 102})
PERMISSION_CODES = frozenset({10}) | frozenset(range(200, 300))

SECRET_NAME_TEMPLATE = "facebook_page_token_{page_id}"


class FacebookAPIError(Exception):
    """A Graph API error, parsed from the ``error`` object of the response body."""

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        subcode: int | None = None,
        type: str | None = None,  # noqa: A002 - mirrors the Graph field name
        fbtrace_id: str | None = None,
        http_status: int | None = None,
        is_transient: bool = False,
        raw: Mapping[str, Any] | None = None,
    ):
        self.message = message
        self.code = code
        self.subcode = subcode
        self.type = type
        self.fbtrace_id = fbtrace_id
        self.http_status = http_status
        self._is_transient_flag = is_transient
        self.raw = dict(raw or {})
        bits = [f"code={code}"]
        if subcode is not None:
            bits.append(f"subcode={subcode}")
        if type:
            bits.append(f"type={type}")
        if http_status is not None:
            bits.append(f"http={http_status}")
        if fbtrace_id:
            bits.append(f"fbtrace_id={fbtrace_id}")
        super().__init__(f"Facebook Graph API error: {message} ({', '.join(bits)})")

    @property
    def is_auth_error(self) -> bool:
        """True for an invalid/expired token or a missing permission. Re-connecting the Page fixes these."""
        return self.code in AUTH_CODES or self.code in PERMISSION_CODES

    @property
    def is_transient(self) -> bool:
        """True when retrying the same request later may succeed."""
        if self.is_auth_error:
            return False
        if self.code in TRANSIENT_CODES or self._is_transient_flag:
            return True
        return self.http_status is not None and self.http_status >= 500

    @classmethod
    def from_response(cls, response: httpx.Response) -> FacebookAPIError:
        """Build an error from a failed (or error-bearing) HTTP response, tolerating non-JSON bodies."""
        try:
            body = response.json()
        except ValueError:
            body = None
        return cls.from_body(body, http_status=response.status_code, fallback_text=response.text[:500])

    @classmethod
    def from_body(cls, body: Any, *, http_status: int | None = None, fallback_text: str = "") -> FacebookAPIError:
        if isinstance(body, dict) and isinstance(body.get("error"), dict):
            err = body["error"]
            return cls(
                str(err.get("error_user_msg") or err.get("message") or "unknown error"),
                code=_as_int(err.get("code")),
                subcode=_as_int(err.get("error_subcode")),
                type=err.get("type"),
                fbtrace_id=err.get("fbtrace_id"),
                http_status=http_status,
                is_transient=bool(err.get("is_transient")),
                raw=err,
            )
        if isinstance(body, dict) and isinstance(body.get("debug_info"), dict):  # rupload.facebook.com format
            dbg = body["debug_info"]
            return cls(
                str(dbg.get("message") or "upload error"),
                type=dbg.get("type"),
                http_status=http_status,
                is_transient=bool(dbg.get("retriable")),
                raw=dbg,
            )
        return cls(fallback_text or f"HTTP {http_status}", http_status=http_status)


class FacebookTokenMissing(RuntimeError):
    """No Page access token is stored for the requested Page."""


def _as_int(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (TypeError, ValueError):
        return None


class GraphClient:
    """Graph API client bound to one Page and its Page access token.

    Args:
        page_id: numeric Facebook Page id.
        access_token: a Page access token with ``pages_manage_posts``, ``pages_read_engagement``,
            ``pages_show_list``, ``read_insights`` and ``publish_video`` (video uploads need Meta app review).
        version: Graph API version, e.g. ``"v21.0"``. Defaults to ``Settings.meta_graph_version``.
        http: an ``httpx.Client`` to use (tests inject one); otherwise the client owns and closes its own.
        app_secret: Meta app secret for ``appsecret_proof``. Defaults to ``Settings.meta_app_secret``.
        max_retries: retries after the first attempt for transient errors.
        backoff_base / backoff_max: seconds; delay = min(max, base * 2**attempt) plus up to 25% jitter.
        token_transport: ``"header"`` (default, ``Authorization: OAuth``) or ``"query"`` (``access_token=``).
        sleep: injectable for tests.
    """

    def __init__(
        self,
        page_id: str,
        access_token: str,
        version: str | None = None,
        http: httpx.Client | None = None,
        *,
        app_secret: str | None = None,
        max_retries: int = 5,
        backoff_base: float = 2.0,
        backoff_max: float = 60.0,
        token_transport: Literal["header", "query"] = "header",
        graph_host: str = GRAPH_HOST,
        video_host: str = GRAPH_VIDEO_HOST,
        rupload_host: str = RUPLOAD_HOST,
        sleep: Callable[[float], None] = time.sleep,
    ):
        if not page_id or not str(page_id).strip():
            raise ValueError("page_id is required")
        if not access_token:
            raise ValueError("access_token is required")
        from ytagent.config import get_settings

        settings = get_settings()
        self.page_id = str(page_id).strip()
        self.access_token = access_token
        self.version = version or settings.meta_graph_version
        self.app_secret = app_secret if app_secret is not None else settings.meta_app_secret
        self.max_retries = max(0, max_retries)
        self.backoff_base = backoff_base
        self.backoff_max = backoff_max
        self.token_transport = token_transport
        self.graph_host = graph_host.rstrip("/")
        self.video_host = video_host.rstrip("/")
        self.rupload_host = rupload_host.rstrip("/")
        self._sleep = sleep
        self._owns_http = http is None
        self.http = http or httpx.Client(timeout=httpx.Timeout(300.0, connect=15.0))

    # ---------------------------------------------------------------- construction / lifecycle
    @classmethod
    def secret_name(cls, page_id: str) -> str:
        return SECRET_NAME_TEMPLATE.format(page_id=page_id)

    @classmethod
    def from_store(cls, page_id: str, store: SecretStore | None = None, **kwargs: Any) -> GraphClient:
        """Build a client using the Page token stored under ``facebook_page_token_<page_id>``."""
        store = store or SecretStore()
        token = store.get(cls.secret_name(page_id))
        if not token:
            raise FacebookTokenMissing(
                f"no Page access token stored as {cls.secret_name(page_id)!r}; connect the Facebook Page first"
            )
        return cls(page_id, token, **kwargs)

    def close(self) -> None:
        if self._owns_http:
            self.http.close()

    def __enter__(self) -> GraphClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ---------------------------------------------------------------- URLs and auth
    def url(self, path: str, *, host: str | None = None) -> str:
        """Absolute URL for a Graph path (``"/123/videos"``) on the given host (Graph by default)."""
        if path.startswith(("http://", "https://")):
            return path
        return f"{(host or self.graph_host)}/{self.version}/{path.lstrip('/')}"

    def rupload_url(self, video_id: str) -> str:
        return f"{self.rupload_host}/video-upload/{self.version}/{video_id}"

    def _appsecret_proof(self) -> str | None:
        if not self.app_secret:
            return None
        return hmac.new(self.app_secret.encode(), self.access_token.encode(), hashlib.sha256).hexdigest()

    def auth_headers(self) -> dict[str, str]:
        return {"Authorization": f"OAuth {self.access_token}"}

    # ---------------------------------------------------------------- requests
    def request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        data: Mapping[str, Any] | None = None,
        files: Mapping[str, Any] | None = None,
        content: bytes | None = None,
        headers: Mapping[str, str] | None = None,
        host: str | None = None,
        graph_auth: bool = True,
    ) -> dict[str, Any]:
        """Send one request with retries and return the decoded JSON object.

        ``path`` may be a Graph path or an absolute URL (paging ``next`` links, rupload URLs). With
        ``graph_auth=False`` only ``headers`` are sent (no token/appsecret_proof added).
        Raises :class:`FacebookAPIError` on a Graph error after retries are exhausted.
        """
        url = self.url(path, host=host)
        q: dict[str, Any] = {k: _fmt(v) for k, v in (params or {}).items() if v is not None}
        h: dict[str, str] = dict(headers or {})
        if graph_auth:
            proof = self._appsecret_proof()
            if proof and "appsecret_proof=" not in url:
                q["appsecret_proof"] = proof
            if self.token_transport == "header":
                h.setdefault("Authorization", f"OAuth {self.access_token}")
            elif "access_token=" not in url:
                q["access_token"] = self.access_token
        form = {k: _fmt(v) for k, v in (data or {}).items() if v is not None} if data is not None else None

        attempt = 0
        while True:
            try:
                resp = self.http.request(
                    method, url, params=q or None, data=form, files=files, content=content, headers=h or None
                )
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise FacebookAPIError(f"network error: {exc}", is_transient=True) from exc
                self._backoff(attempt, f"{type(exc).__name__}: {exc}", None)
                attempt += 1
                continue

            error: FacebookAPIError | None = None
            body: Any = None
            if resp.status_code >= 400:
                error = FacebookAPIError.from_response(resp)
            else:
                try:
                    body = resp.json()
                except ValueError:
                    body = {"raw": resp.text}
                if isinstance(body, dict) and "error" in body:
                    error = FacebookAPIError.from_body(body, http_status=resp.status_code)

            if error is None:
                return body if isinstance(body, dict) else {"result": body}
            if not error.is_transient or attempt >= self.max_retries:
                raise error
            self._backoff(attempt, str(error), resp.headers.get("Retry-After"))
            attempt += 1

    def _backoff(self, attempt: int, reason: str, retry_after: str | None) -> None:
        delay = min(self.backoff_max, self.backoff_base * (2**attempt))
        delay *= 1 + random.random() * 0.25
        if retry_after:
            try:
                delay = max(delay, min(self.backoff_max, float(retry_after)))
            except ValueError:
                pass
        log.warning("Graph API transient failure (attempt %d/%d), retrying in %.1fs: %s",
                    attempt + 1, self.max_retries + 1, delay, reason)
        self._sleep(delay)

    def get(self, path: str, **params: Any) -> dict[str, Any]:
        """GET a Graph path with query parameters."""
        return self.request("GET", path, params=params)

    def post(
        self,
        path: str,
        data: Mapping[str, Any] | None = None,
        *,
        files: Mapping[str, Any] | None = None,
        host: str | None = None,
    ) -> dict[str, Any]:
        """POST form fields (and optional multipart files) to a Graph path."""
        return self.request("POST", path, data=data or {}, files=files, host=host)

    def paginate(self, path: str, *, max_pages: int = 1000, **params: Any) -> Iterator[dict[str, Any]]:
        """Yield every item in ``data`` across pages, following ``paging.next``."""
        page = self.get(path, **params)
        for _ in range(max_pages):
            yield from page.get("data") or []
            nxt = (page.get("paging") or {}).get("next")
            if not nxt:
                return
            page = self.request("GET", nxt)
        log.warning("stopped paginating %s after %d pages", path, max_pages)


def _fmt(v: Any) -> Any:
    """Graph expects lowercase booleans and comma-joined lists."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (list, tuple)):
        return ",".join(str(x) for x in v)
    return v
