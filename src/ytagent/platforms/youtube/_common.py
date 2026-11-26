"""Helpers shared by the YouTube clients: retry with backoff, HttpError parsing, ISO-8601 / RFC 3339 parsing.

Everything here is private to ``ytagent.platforms.youtube``; other modules import the public names from the
package ``__init__``.
"""

from __future__ import annotations

import json
import logging
import random
import re
import ssl
import time
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, date, datetime
from typing import Any, TypeVar

from googleapiclient.errors import HttpError

from ytagent.platforms.youtube.quota import QuotaExceeded

log = logging.getLogger(__name__)

T = TypeVar("T")

#: HTTP statuses that are worth retrying (server-side or throttling).
RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
#: ``errors[].reason`` values on a 403 that mean "slow down", not "you may not".
RETRYABLE_403_REASONS = frozenset({"rateLimitExceeded", "userRateLimitExceeded", "backendError"})
#: ``errors[].reason`` values meaning the daily project quota is gone (retrying will not help today).
QUOTA_REASONS = frozenset({"quotaExceeded", "dailyLimitExceeded"})

DEFAULT_MAX_RETRIES = 5
DEFAULT_BACKOFF_BASE_S = 1.0
DEFAULT_BACKOFF_MAX_S = 64.0


def _transient_exception_types() -> tuple[type[BaseException], ...]:
    types: list[type[BaseException]] = [ConnectionError, TimeoutError, ssl.SSLError]
    try:  # httplib2 is the default transport of googleapiclient
        import httplib2

        types.append(httplib2.HttpLib2Error)
    except ImportError:  # pragma: no cover - always installed with googleapiclient
        pass
    try:
        from google.auth.exceptions import TransportError

        types.append(TransportError)
    except ImportError:  # pragma: no cover
        pass
    return tuple(types)


TRANSIENT_EXCEPTIONS = _transient_exception_types()


# ---------------------------------------------------------------- HttpError inspection
def http_status(err: HttpError) -> int | None:
    """HTTP status code of a googleapiclient ``HttpError`` (None if it cannot be determined)."""
    code = getattr(err, "status_code", None)
    if code is None:
        resp = getattr(err, "resp", None)
        code = getattr(resp, "status", None)
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def http_error_reasons(err: HttpError) -> set[str]:
    """The ``error.errors[].reason`` strings of a Google API error body (empty set if unparseable)."""
    content = getattr(err, "content", b"") or b""
    if isinstance(content, bytes):
        content = content.decode("utf-8", "replace")
    try:
        body = json.loads(content)
    except (ValueError, TypeError):
        return set()
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return set()
    reasons = {e.get("reason") for e in error.get("errors", []) if isinstance(e, dict) and e.get("reason")}
    # Newer APIs put the reason in error.details[].reason or error.status.
    for d in error.get("details", []) or []:
        if isinstance(d, dict) and d.get("reason"):
            reasons.add(d["reason"])
    return {str(r) for r in reasons}


def http_error_message(err: HttpError) -> str:
    content = getattr(err, "content", b"") or b""
    if isinstance(content, bytes):
        content = content.decode("utf-8", "replace")
    try:
        body = json.loads(content)
        return str(body["error"]["message"])
    except (ValueError, TypeError, KeyError):
        return str(err)


def is_retryable(exc: BaseException) -> bool:
    """True for errors a retry with backoff can plausibly fix."""
    if isinstance(exc, HttpError):
        status = http_status(exc)
        if status in RETRYABLE_STATUSES:
            return True
        if status == 403 and http_error_reasons(exc) & RETRYABLE_403_REASONS:
            return True
        return False
    return isinstance(exc, TRANSIENT_EXCEPTIONS)


def raise_if_quota_error(exc: BaseException) -> None:
    """Translate Google's own 'daily quota exhausted' 403 into :class:`QuotaExceeded`."""
    if isinstance(exc, HttpError) and http_status(exc) == 403 and http_error_reasons(exc) & QUOTA_REASONS:
        raise QuotaExceeded(f"Google reports the daily API quota is exhausted: {http_error_message(exc)}") from exc


def backoff_delay(attempt: int, base: float = DEFAULT_BACKOFF_BASE_S, cap: float = DEFAULT_BACKOFF_MAX_S) -> float:
    """Exponential backoff with full jitter: ``uniform(0.5, 1) * min(cap, base * 2**attempt)``."""
    return min(cap, base * (2**attempt)) * (0.5 + random.random() / 2)


def call_with_retry(
    fn: Callable[[], T],
    *,
    what: str,
    max_retries: int = DEFAULT_MAX_RETRIES,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run ``fn`` and retry transient failures (5xx, 429, rate-limit 403, connection errors) with backoff.

    Non-transient errors propagate immediately; a Google 'quotaExceeded' 403 becomes :class:`QuotaExceeded`.
    """
    attempt = 0
    while True:
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - classified below
            raise_if_quota_error(exc)
            if not is_retryable(exc) or attempt >= max_retries:
                raise
            delay = backoff_delay(attempt)
            log.warning("%s failed (%s); retry %d/%d in %.1fs", what, _describe(exc), attempt + 1, max_retries, delay)
            sleep(delay)
            attempt += 1


def execute(request: Any, *, what: str, max_retries: int = DEFAULT_MAX_RETRIES,
            sleep: Callable[[float], None] = time.sleep) -> dict:
    """``request.execute()`` with :func:`call_with_retry`. Returns the response dict (``{}`` for empty bodies)."""
    result = call_with_retry(request.execute, what=what, max_retries=max_retries, sleep=sleep)
    return result if isinstance(result, dict) else {}


def _describe(exc: BaseException) -> str:
    if isinstance(exc, HttpError):
        reasons = ",".join(sorted(http_error_reasons(exc))) or "-"
        return f"HTTP {http_status(exc)} {reasons}"
    return f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------- parsing
_DURATION_RE = re.compile(
    r"^P(?:(?P<weeks>\d+(?:\.\d+)?)W)?(?:(?P<days>\d+(?:\.\d+)?)D)?"
    r"(?:T(?:(?P<hours>\d+(?:\.\d+)?)H)?(?:(?P<minutes>\d+(?:\.\d+)?)M)?(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?$"
)


def parse_duration(value: str | None) -> float | None:
    """Parse an ISO-8601 duration as used by YouTube (``PT1H2M3S``, ``PT45S``, ``P1DT2H``) into seconds.

    Returns None for empty / unparseable input (live streams report ``P0D`` which parses to 0.0).
    """
    if not value:
        return None
    m = _DURATION_RE.match(value.strip())
    if not m or value.strip() in ("P", "PT"):
        return None
    parts = {k: float(v) if v else 0.0 for k, v in m.groupdict().items()}
    return (
        parts["weeks"] * 7 * 86400
        + parts["days"] * 86400
        + parts["hours"] * 3600
        + parts["minutes"] * 60
        + parts["seconds"]
    )


def parse_rfc3339(value: str | None) -> datetime | None:
    """Parse a Google RFC 3339 timestamp into a naive-UTC datetime (the project's storage convention)."""
    if not value:
        return None
    s = value.strip()
    if s.endswith("Z") or s.endswith("z"):
        s = s[:-1] + "+00:00"
    # Python < 3.11 can't handle >6 fractional digits; trim defensively.
    s = re.sub(r"(\.\d{6})\d+", r"\1", s)
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        log.warning("unparseable timestamp %r", value)
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def to_utc(dt: datetime) -> datetime:
    """Aware UTC datetime. Naive input is taken to be UTC (project convention)."""
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def format_rfc3339_z(dt: datetime) -> str:
    """``2026-11-25T15:00:00Z`` - the form YouTube expects for ``publishAt`` and ``publishedAfter``."""
    return to_utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_date(value: Any) -> date:
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def chunked(items: Sequence[T], size: int) -> Iterator[list[T]]:
    for i in range(0, len(items), size):
        yield list(items[i : i + size])


def to_int(v: Any) -> int | None:
    if v is None or v == "":
        return None
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def to_float(v: Any) -> float | None:
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def utc_now() -> datetime:
    return datetime.now(UTC)
