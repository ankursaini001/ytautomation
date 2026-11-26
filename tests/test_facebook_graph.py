"""GraphClient: auth transport, error parsing, retry policy, pagination, token storage."""

from __future__ import annotations

import hashlib
import hmac

import httpx
import pytest
import respx

from ytagent.platforms.facebook.graph import FacebookAPIError, FacebookTokenMissing, GraphClient

BASE = "https://graph.facebook.com/v21.0"


def _err(code: int, message: str = "boom", **extra) -> dict:
    return {"error": {"message": message, "type": "OAuthException", "code": code, "fbtrace_id": "TRACE1", **extra}}


@pytest.fixture
def sleeps() -> list[float]:
    return []


@pytest.fixture
def client(sleeps):
    with httpx.Client() as http:
        yield GraphClient("PAGE1", "TOKEN", version="v21.0", http=http, app_secret="", sleep=sleeps.append)


@respx.mock
def test_get_sends_token_in_header_not_url(client):
    route = respx.get(f"{BASE}/PAGE1").mock(return_value=httpx.Response(200, json={"id": "PAGE1"}))
    assert client.get("/PAGE1", fields="id,name") == {"id": "PAGE1"}
    req = route.calls.last.request
    assert req.headers["Authorization"] == "OAuth TOKEN"
    assert "TOKEN" not in str(req.url)
    assert req.url.params["fields"] == "id,name"


@respx.mock
def test_query_transport_and_appsecret_proof(sleeps):
    with httpx.Client() as http:
        c = GraphClient("PAGE1", "TOKEN", version="v21.0", http=http, app_secret="SECRET",
                        token_transport="query", sleep=sleeps.append)
        route = respx.get(f"{BASE}/me").mock(return_value=httpx.Response(200, json={"id": "1"}))
        c.get("/me")
    params = route.calls.last.request.url.params
    assert params["access_token"] == "TOKEN"
    assert params["appsecret_proof"] == hmac.new(b"SECRET", b"TOKEN", hashlib.sha256).hexdigest()


@respx.mock
def test_retries_rate_limit_code_4_then_succeeds(client, sleeps):
    route = respx.get(f"{BASE}/PAGE1").mock(
        side_effect=[
            httpx.Response(400, json=_err(4, "Application request limit reached")),
            httpx.Response(400, json=_err(17, "User request limit reached")),
            httpx.Response(200, json={"ok": True}),
        ]
    )
    assert client.get("/PAGE1") == {"ok": True}
    assert route.call_count == 3
    assert len(sleeps) == 2 and sleeps[1] > sleeps[0] > 0


@respx.mock
def test_never_retries_auth_error_190(client, sleeps):
    route = respx.get(f"{BASE}/PAGE1").mock(
        return_value=httpx.Response(400, json=_err(190, "Error validating access token", error_subcode=463))
    )
    with pytest.raises(FacebookAPIError) as ei:
        client.get("/PAGE1")
    err = ei.value
    assert route.call_count == 1 and sleeps == []
    assert (err.code, err.subcode, err.type, err.fbtrace_id) == (190, 463, "OAuthException", "TRACE1")
    assert err.is_auth_error and not err.is_transient
    assert "Error validating access token" in str(err)


@respx.mock
def test_does_not_retry_permanent_error(client, sleeps):
    route = respx.get(f"{BASE}/PAGE1").mock(return_value=httpx.Response(400, json=_err(100, "Invalid parameter")))
    with pytest.raises(FacebookAPIError) as ei:
        client.get("/PAGE1")
    assert ei.value.code == 100 and route.call_count == 1 and sleeps == []


@respx.mock
def test_retries_5xx_until_exhausted(sleeps):
    with httpx.Client() as http:
        c = GraphClient("PAGE1", "TOKEN", version="v21.0", http=http, app_secret="", max_retries=2,
                        sleep=sleeps.append)
        route = respx.get(f"{BASE}/PAGE1").mock(return_value=httpx.Response(503, text="Service Unavailable"))
        with pytest.raises(FacebookAPIError) as ei:
            c.get("/PAGE1")
    assert route.call_count == 3 and len(sleeps) == 2
    assert ei.value.http_status == 503 and ei.value.is_transient


@respx.mock
def test_retries_network_errors(client, sleeps):
    route = respx.get(f"{BASE}/PAGE1").mock(
        side_effect=[httpx.ConnectError("reset"), httpx.Response(200, json={"ok": 1})]
    )
    assert client.get("/PAGE1") == {"ok": 1}
    assert route.call_count == 2 and len(sleeps) == 1


@respx.mock
def test_is_transient_flag_honoured(client, sleeps):
    respx.get(f"{BASE}/PAGE1").mock(
        side_effect=[httpx.Response(400, json=_err(9007, "temporary", is_transient=True)),
                     httpx.Response(200, json={"ok": 1})]
    )
    assert client.get("/PAGE1") == {"ok": 1}


@respx.mock
def test_error_in_200_body_is_raised(client):
    respx.get(f"{BASE}/PAGE1").mock(return_value=httpx.Response(200, json=_err(100, "bad")))
    with pytest.raises(FacebookAPIError):
        client.get("/PAGE1")


@respx.mock
def test_non_dict_json_is_wrapped(client):
    respx.post(f"{BASE}/123").mock(return_value=httpx.Response(200, json=True))
    assert client.post("/123", {"published": False}) == {"result": True}


@respx.mock
def test_post_encodes_booleans(client):
    route = respx.post(f"{BASE}/123").mock(return_value=httpx.Response(200, json={"success": True}))
    client.post("/123", {"published": False, "scheduled_publish_time": 1700000000})
    body = route.calls.last.request.content.decode()
    assert "published=false" in body and "scheduled_publish_time=1700000000" in body


@respx.mock
def test_paginate_follows_next(client):
    nxt = f"{BASE}/PAGE1/videos?after=CUR2&fields=id"
    respx.get(f"{BASE}/PAGE1/videos", params={"after": "CUR2"}).mock(
        return_value=httpx.Response(200, json={"data": [{"id": "3"}], "paging": {}})
    )
    respx.get(f"{BASE}/PAGE1/videos").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "1"}, {"id": "2"}], "paging": {"next": nxt}})
    )
    assert [x["id"] for x in client.paginate("/PAGE1/videos", fields="id")] == ["1", "2", "3"]


def test_rupload_error_format_parsed():
    err = FacebookAPIError.from_body({"debug_info": {"retriable": True, "type": "ProcessingFailedError",
                                                     "message": "Request processing failed"}}, http_status=500)
    assert err.is_transient and err.type == "ProcessingFailedError"


class _FakeStore:
    def __init__(self, values: dict[str, str]):
        self.values = values

    def get(self, name: str) -> str | None:
        return self.values.get(name)


def test_from_store_reads_page_token():
    c = GraphClient.from_store("PAGE9", store=_FakeStore({"facebook_page_token_PAGE9": "T9"}), app_secret="",
                               version="v21.0")
    try:
        assert c.page_id == "PAGE9" and c.access_token == "T9" and c.version == "v21.0"
    finally:
        c.close()


def test_from_store_missing_token():
    with pytest.raises(FacebookTokenMissing, match="facebook_page_token_PAGE9"):
        GraphClient.from_store("PAGE9", store=_FakeStore({}))


def test_version_defaults_to_settings():
    from ytagent.config import get_settings

    with httpx.Client() as http:
        c = GraphClient("P", "T", http=http, app_secret="")
        assert c.version == get_settings().meta_graph_version
