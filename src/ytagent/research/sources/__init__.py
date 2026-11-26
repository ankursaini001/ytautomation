"""Shared plumbing for research sources: HTTP client construction, retry with backoff, error types.

Every source takes an injectable ``httpx.Client`` so tests can route traffic through ``respx`` and production
can share one connection pool. When no client is given, one is built with ``Settings.http_user_agent`` and a
sane timeout, and the source owns (and closes) it.

Concrete sources live in the submodules (``news``, ``reddit``, ``wikipedia``, ``rss``, ``trends``,
``youtube_trends``); they are not re-exported here to keep imports cycle-free.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx

from ytagent.config import Settings, get_settings

log = logging.getLogger(__name__)

RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
DEFAULT_TIMEOUT = httpx.Timeout(15.0, connect=10.0)


class SourceError(RuntimeError):
    """A source could not produce data (network failure, bad status after retries, unparseable payload)."""


class SourceDisabled(SourceError):
    """A source is switched off for this run (e.g. an optional dependency is missing)."""


def build_client(user_agent: str | None = None, timeout: httpx.Timeout | float | None = None) -> httpx.Client:
    """Create an ``httpx.Client`` with the research user agent, timeouts and redirects enabled."""
    ua = user_agent or get_settings().http_user_agent
    return httpx.Client(
        headers={"User-Agent": ua},
        timeout=timeout if timeout is not None else DEFAULT_TIMEOUT,
        follow_redirects=True,
    )


def _retry_after_seconds(resp: httpx.Response) -> float | None:
    raw = resp.headers.get("Retry-After")
    if not raw:
        return None
    raw = raw.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def request_with_retry(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    params: Mapping[str, Any] | None = None,
    headers: Mapping[str, str] | None = None,
    retries: int = 3,
    backoff: float = 1.0,
    max_backoff: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
) -> httpx.Response:
    """Send a request, retrying on 429 / 5xx and transport errors with exponential backoff.

    ``Retry-After`` is honoured (capped at ``max_backoff``). Non-retryable 4xx responses and exhausted retries
    raise ``SourceError`` with the status code in the message. Returns the successful response.
    """
    attempts = max(1, retries + 1)
    last_problem = ""
    for attempt in range(attempts):
        try:
            resp = client.request(method, url, params=params, headers=headers)
        except httpx.TransportError as e:
            last_problem = f"{type(e).__name__}: {e}"
            wait = None
        else:
            if resp.status_code < 400:
                return resp
            if resp.status_code not in RETRY_STATUSES:
                raise SourceError(f"{method} {url} -> HTTP {resp.status_code}")
            last_problem = f"HTTP {resp.status_code}"
            wait = _retry_after_seconds(resp)
        if attempt == attempts - 1:
            break
        delay = min(max_backoff, wait if wait is not None else backoff * (2**attempt))
        log.info("retrying %s %s after %s (%.1fs, attempt %d/%d)", method, url, last_problem, delay,
                 attempt + 1, attempts)
        sleep(delay)
    raise SourceError(f"{method} {url} failed after {attempts} attempts: {last_problem}")


def to_naive_utc(dt: datetime | None) -> datetime | None:
    """Normalise an aware or naive datetime to naive UTC (the convention used across the database)."""
    if dt is None:
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


class HttpSource:
    """Base class: holds the client, user agent and retry policy shared by every HTTP-backed source."""

    name: str = "http"

    def __init__(
        self,
        client: httpx.Client | None = None,
        *,
        settings: Settings | None = None,
        user_agent: str | None = None,
        retries: int = 3,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.settings = settings or get_settings()
        self.user_agent = user_agent or self.settings.http_user_agent
        self._owns_client = client is None
        self.client = client or build_client(self.user_agent)
        self.retries = retries
        self.backoff = backoff
        self.sleep = sleep

    def _get(self, url: str, params: Mapping[str, Any] | None = None,
             headers: Mapping[str, str] | None = None) -> httpx.Response:
        merged = {"User-Agent": self.user_agent}
        if headers:
            merged.update(headers)
        return request_with_retry(self.client, "GET", url, params=params, headers=merged,
                                  retries=self.retries, backoff=self.backoff, sleep=self.sleep)

    def _get_json(self, url: str, params: Mapping[str, Any] | None = None) -> Any:
        resp = self._get(url, params=params, headers={"Accept": "application/json"})
        try:
            return resp.json()
        except ValueError as e:
            raise SourceError(f"GET {url} returned invalid JSON: {e}") from e

    def close(self) -> None:
        """Close the HTTP client if this source created it."""
        if self._owns_client:
            self.client.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_TIMEOUT",
    "RETRY_STATUSES",
    "HttpSource",
    "SourceDisabled",
    "SourceError",
    "build_client",
    "request_with_retry",
    "to_naive_utc",
]
