from __future__ import annotations

import json
from datetime import datetime, timedelta

import pytest
from google.oauth2.credentials import Credentials
from test_youtube_fakes import FakeResource

from ytagent.db.models import AuditLog, utcnow
from ytagent.platforms.youtube import auth


class MemoryStore:
    def __init__(self):
        self.data: dict[str, dict] = {}

    def get_json(self, name):
        return self.data.get(name)

    def set_json(self, name, value):
        self.data[name] = value

    def delete(self, name):
        self.data.pop(name, None)


def make_creds(expiry: datetime | None, token="tok", refresh="refresh-1") -> Credentials:
    return Credentials(token=token, refresh_token=refresh, token_uri="https://oauth2.googleapis.com/token",
                       client_id="cid", client_secret="csecret", scopes=auth.SCOPES, expiry=expiry)


class FakeFlow:
    def __init__(self, creds):
        self.creds = creds
        self.kwargs = None

    def run_local_server(self, **kwargs):
        self.kwargs = kwargs
        return self.creds


class FakeTokenResponse:
    def __init__(self, status: int, payload: dict):
        self.status = status
        self.data = json.dumps(payload).encode()
        self.headers = {"content-type": "application/json"}


class FakeTokenRequest:
    def __init__(self, status=200, payload=None):
        self.status = status
        self.payload = payload or {"access_token": "new-token", "expires_in": 3600, "token_type": "Bearer"}
        self.calls = []

    def __call__(self, url, method="GET", body=None, headers=None, **kwargs):
        self.calls.append((method, url))
        return FakeTokenResponse(self.status, self.payload)


def channel_resource(channel_id="UC_test", title="AI & Tech"):
    return FakeResource({"channels.list": {"items": [{"id": channel_id,
                                                       "snippet": {"title": title, "customUrl": "@aitech"}}]}})


def test_scopes_cover_upload_captions_analytics_and_revenue():
    assert set(auth.SCOPES) == {
        "https://www.googleapis.com/auth/youtube.upload",
        "https://www.googleapis.com/auth/youtube.force-ssl",
        "https://www.googleapis.com/auth/yt-analytics.readonly",
        "https://www.googleapis.com/auth/yt-analytics-monetary.readonly",
    }


def test_get_credentials_without_token_tells_user_what_to_run():
    with pytest.raises(auth.NotAuthorizedError, match="ytagent youtube auth ai_tech"):
        auth.get_credentials("ai_tech", store=MemoryStore())


def test_get_credentials_returns_valid_token_without_refresh():
    store = MemoryStore()
    auth.save_credentials("ai_tech", make_creds(utcnow() + timedelta(hours=1)), store=store)
    req = FakeTokenRequest()
    creds = auth.get_credentials("ai_tech", store=store, request=req)
    assert creds.token == "tok" and req.calls == []
    assert "youtube_oauth_ai_tech" in store.data


def test_expired_token_is_refreshed_and_persisted():
    store = MemoryStore()
    auth.save_credentials("ai_tech", make_creds(utcnow() - timedelta(hours=1)), store=store)
    req = FakeTokenRequest()
    creds = auth.get_credentials("ai_tech", store=store, request=req)
    assert creds.token == "new-token"
    assert req.calls and req.calls[0][0] == "POST"
    saved = store.data["youtube_oauth_ai_tech"]
    assert saved["token"] == "new-token" and saved["refresh_token"] == "refresh-1"


def test_revoked_refresh_token_raises_not_authorized():
    store = MemoryStore()
    auth.save_credentials("ai_tech", make_creds(utcnow() - timedelta(hours=1)), store=store)
    req = FakeTokenRequest(status=400, payload={"error": "invalid_grant", "error_description": "revoked"})
    with pytest.raises(auth.NotAuthorizedError, match="ytagent youtube auth ai_tech"):
        auth.get_credentials("ai_tech", store=store, request=req)


def test_expired_token_without_refresh_token():
    store = MemoryStore()
    store.set_json("youtube_oauth_ai_tech", {"token": "t", "refresh_token": "", "client_id": "c",
                                              "client_secret": "s", "expiry": "2020-01-01T00:00:00Z"})
    with pytest.raises(auth.NotAuthorizedError):
        auth.get_credentials("ai_tech", store=store, request=FakeTokenRequest())


def test_authorize_runs_offline_consent_and_stores_token(session, tmp_path):
    store = MemoryStore()
    flow = FakeFlow(make_creds(utcnow() + timedelta(hours=1)))
    seen = {}

    def factory(path, scopes):
        seen["path"], seen["scopes"] = path, scopes
        return flow

    creds = auth.authorize("ai_tech", expected_channel_id="UC_test", client_secrets_file=tmp_path / "cs.json",
                           store=store, flow_factory=factory, youtube_factory=lambda c: channel_resource(),
                           session=session, actor="human:owner")
    assert creds is flow.creds
    assert seen["scopes"] == auth.SCOPES
    assert flow.kwargs["access_type"] == "offline" and flow.kwargs["prompt"] == "consent"
    assert "Brand Account" in flow.kwargs["authorization_prompt_message"]
    assert store.data["youtube_oauth_ai_tech"]["refresh_token"] == "refresh-1"
    entry = session.query(AuditLog).one()
    assert entry.action == "youtube.authorized" and entry.details["channel_id"] == "UC_test"


def test_authorize_refuses_wrong_brand_account(tmp_path):
    store = MemoryStore()
    flow = FakeFlow(make_creds(utcnow() + timedelta(hours=1)))
    with pytest.raises(auth.WrongChannelError, match="Brand"):
        auth.authorize("ai_tech", expected_channel_id="UC_test", client_secrets_file=tmp_path / "cs.json",
                       store=store, flow_factory=lambda p, s: flow,
                       youtube_factory=lambda c: channel_resource(channel_id="UC_personal"))
    assert store.data == {}


def test_authorize_requires_refresh_token(tmp_path):
    flow = FakeFlow(make_creds(utcnow() + timedelta(hours=1), refresh=None))
    with pytest.raises(auth.NotAuthorizedError, match="refresh token"):
        auth.authorize("ai_tech", client_secrets_file=tmp_path / "cs.json", store=MemoryStore(),
                       flow_factory=lambda p, s: flow)


def test_authorize_missing_client_secrets_file_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="Desktop app"):
        auth.authorize("ai_tech", client_secrets_file=tmp_path / "missing.json", store=MemoryStore())


def test_whoami():
    yt = channel_resource()
    assert auth.whoami(youtube=yt) == {"channel_id": "UC_test", "title": "AI & Tech", "custom_url": "@aitech"}
    assert yt.calls_to("channels.list")[0] == {"part": "snippet", "mine": True}
    with pytest.raises(auth.NotAuthorizedError, match="Brand Account"):
        auth.whoami(youtube=FakeResource({"channels.list": {"items": []}}))
