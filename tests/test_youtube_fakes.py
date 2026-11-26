"""Fake googleapiclient resources for the YouTube tests (no network), plus self-tests of the shared helpers.

``FakeResource({"videos.list": ..., "videos.insert": [...]})`` mimics ``resource.videos().list(**kw).execute()``.
A handler is either a dict (returned every time), a list (a queue; each element a dict, an ``(progress, dict)``
tuple for ``next_chunk``, or an exception to raise), or a callable ``(kwargs) -> dict`` that may raise.
Every call is recorded in ``resource.calls`` as ``(op, kwargs)``.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httplib2
import pytest
from googleapiclient.errors import HttpError

from ytagent.platforms.youtube import _common
from ytagent.platforms.youtube.quota import QuotaExceeded


def http_error(status: int, reason: str = "", message: str = "error") -> HttpError:
    resp = httplib2.Response({"status": status})
    resp.reason = message
    body = {"error": {"code": status, "message": message, "errors": [{"reason": reason, "message": message}]}}
    return HttpError(resp, json.dumps(body).encode(), uri="https://www.googleapis.com/fake")


class FakeRequest:
    def __init__(self, resource: FakeResource, op: str, kwargs: dict):
        self.resource, self.op, self.kwargs = resource, op, kwargs

    def _next(self) -> Any:
        handler = self.resource.handlers.get(self.op)
        if handler is None:
            raise AssertionError(f"unexpected API call {self.op}({self.kwargs})")
        if isinstance(handler, list):
            if not handler:
                raise AssertionError(f"no more canned responses for {self.op}")
            item = handler.pop(0)
        elif callable(handler):
            item = handler(self.kwargs)
        else:
            item = handler
        if isinstance(item, BaseException):
            raise item
        return item

    def execute(self, **_: Any) -> Any:
        self.resource.executions.append(self.op)
        return self._next()

    def next_chunk(self, **_: Any) -> Any:
        self.resource.executions.append(self.op)
        item = self._next()
        return item if isinstance(item, tuple) else (None, item)


class _Collection:
    def __init__(self, resource: FakeResource, name: str):
        self._resource, self._name = resource, name

    def __getattr__(self, method: str) -> Callable[..., FakeRequest]:
        def make(**kwargs: Any) -> FakeRequest:
            op = f"{self._name}.{method}"
            self._resource.calls.append((op, kwargs))
            return FakeRequest(self._resource, op, kwargs)

        return make


class FakeResource:
    def __init__(self, handlers: dict[str, Any] | None = None):
        self.handlers: dict[str, Any] = dict(handlers or {})
        self.calls: list[tuple[str, dict]] = []
        self.executions: list[str] = []

    def __getattr__(self, name: str) -> Callable[[], _Collection]:
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda: _Collection(self, name)

    def calls_to(self, op: str) -> list[dict]:
        return [kw for o, kw in self.calls if o == op]


def fake_media(path: str, mimetype: str | None = None, chunksize: int = -1, resumable: bool = False) -> dict:
    return {"path": path, "mimetype": mimetype, "chunksize": chunksize, "resumable": resumable}


def fixed_clock(dt: datetime) -> Callable[[], datetime]:
    return lambda: dt


# ---------------------------------------------------------------- self-tests of _common
def test_call_with_retry_retries_transient_then_succeeds():
    sleeps: list[float] = []
    attempts = iter([http_error(503, "backendError"), ConnectionError("reset"), {"ok": True}])

    def fn():
        item = next(attempts)
        if isinstance(item, BaseException):
            raise item
        return item

    assert _common.call_with_retry(fn, what="x", sleep=sleeps.append) == {"ok": True}
    assert len(sleeps) == 2 and all(s > 0 for s in sleeps)


def test_call_with_retry_does_not_retry_client_errors():
    sleeps: list[float] = []
    with pytest.raises(HttpError):
        _common.call_with_retry(lambda: (_ for _ in ()).throw(http_error(400, "invalidValue")), what="x",
                                sleep=sleeps.append)
    assert sleeps == []


def test_call_with_retry_gives_up_after_max_retries():
    sleeps: list[float] = []

    def fn():
        raise http_error(500)

    with pytest.raises(HttpError):
        _common.call_with_retry(fn, what="x", max_retries=3, sleep=sleeps.append)
    assert len(sleeps) == 3


def test_rate_limit_403_is_retryable_but_quota_403_becomes_quota_exceeded():
    assert _common.is_retryable(http_error(403, "rateLimitExceeded"))
    assert not _common.is_retryable(http_error(403, "forbidden"))
    with pytest.raises(QuotaExceeded):
        _common.call_with_retry(lambda: (_ for _ in ()).throw(http_error(403, "quotaExceeded")), what="x",
                                sleep=lambda s: None)


def test_rfc3339_round_trip():
    assert _common.parse_rfc3339("2026-11-25T15:00:00Z") == datetime(2026, 11, 25, 15, 0)
    assert _common.parse_rfc3339("2026-11-25T10:00:00.123456789-05:00") == datetime(2026, 11, 25, 15, 0, 0, 123456)
    assert _common.parse_rfc3339(None) is None
    assert _common.format_rfc3339_z(datetime(2026, 11, 25, 15, 0)) == "2026-11-25T15:00:00Z"
    assert _common.format_rfc3339_z(datetime(2026, 11, 25, 15, 0, tzinfo=UTC)) == "2026-11-25T15:00:00Z"


def test_fake_resource_records_calls():
    yt = FakeResource({"videos.list": {"items": []}})
    assert yt.videos().list(part="id", id="x").execute() == {"items": []}
    assert yt.calls == [("videos.list", {"part": "id", "id": "x"})]
