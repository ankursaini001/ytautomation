import html
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from ytagent import audit
from ytagent.approval.web import check_bind_allowed, create_app
from ytagent.config import Settings
from ytagent.db.models import (
    ApprovalDecision,
    AuditLog,
    CitationKind,
    DecisionType,
    PermissionRecord,
    PermissionType,
    Platform,
    PublishStatus,
    SourceCitation,
    Video,
    VideoStatus,
    utcnow,
)
from ytagent.pipeline.states import record_decision
from ytagent.platforms.base import UploadRequest, UploadResult
from ytagent.publishing.publisher import Publisher
from ytagent.publishing.scheduling import utc_to_local

ME = audit.human("tester")
TOKEN = "s3cret-token-value"


class FormClient(TestClient):
    """A browser on the loopback dashboard: posts carry the page's form (CSRF) token unless a test overrides it."""

    def __init__(self, app, **kw):
        kw.setdefault("base_url", "http://127.0.0.1:8765")
        super().__init__(app, **kw)

    def post(self, url, *args, data=None, **kw):
        data = dict(data or {})
        data.setdefault("token", self.app.state.form_token)
        return super().post(url, *args, data=data, **kw)


class FakePublisher:
    def __init__(self, platform="youtube"):
        self.platform = platform
        self.uploads: list[UploadRequest] = []
        self.schedules: list = []

    def upload(self, req):
        self.uploads.append(req)
        return UploadResult(platform_video_id=f"yt{len(self.uploads):09d}", status="private")

    def schedule(self, pid, publish_at):
        self.schedules.append((pid, publish_at))

    def get_status(self, pid):
        return {"privacyStatus": "private"}


@pytest.fixture
def settings(tmp_path):
    return Settings(approver_name="tester", data_dir=tmp_path / "data", channels_file=tmp_path / "none.yaml",
                    youtube_api_audited=False, _env_file=None)


@pytest.fixture
def factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@pytest.fixture
def client(factory, settings, monkeypatch):
    monkeypatch.delenv("YTAGENT_DASHBOARD_TOKEN", raising=False)
    return FormClient(create_app(factory, settings, dashboard_token=""))


@pytest.fixture
def thumbs(tmp_path):
    out = []
    for i in range(2):
        p = tmp_path / f"thumb{i}.jpg"
        p.write_bytes(f"thumb-bytes-{i}".encode())
        out.append(str(p))
    return out


@pytest.fixture
def review_video(session, make_video, thumbs):
    v = make_video(status=VideoStatus.READY_FOR_REVIEW, title_options=["Option B title", "Option C title"],
                   thumbnail_paths=thumbs, tags=["ai", "agents"])
    session.add(SourceCitation(video=v, url="https://example.org/study", title="A study", publisher="Example Org",
                               kind=CitationKind.PRIMARY))
    session.add(SourceCitation(video=v, url="javascript:alert(1)", title="evil", kind=CitationKind.OTHER))
    session.add(PermissionRecord(video=v, source_url="https://pexels.com/v/1", source_owner="Jane",
                                 permission_type=PermissionType.LICENSED))
    session.commit()
    return v


def _reload(session, vid):
    session.expire_all()
    return session.get(Video, vid)


def _flash(client, url):
    return client.get(url).text


# ---------------------------------------------------------------- pages
def test_queue_sections(session, client, make_video, review_video, channel):
    health = make_video(status=VideoStatus.DRAFT, is_health=True, title="Sleep and memory")
    uploaded = make_video(status=VideoStatus.UPLOADED_PRIVATE, youtube_video_id="abcdefghijk", title="Uploaded one")
    approved = make_video(status=VideoStatus.APPROVED, title="Approved one")
    make_video(status=VideoStatus.REJECTED, title="Rejected one")
    session.commit()
    page = client.get("/").text
    for v in (review_video, health, uploaded, approved):
        assert f"/video/{v.id}" in page
    assert "Rejected one" not in page
    assert "Ready for review" in page and "reviewer sign-off" in page and "confirm YouTube&#39;s copyright check" in page
    assert "Approved: upload or export" in page


def test_detail_page_shows_everything(client, review_video):
    page = client.get(f"/video/{review_video.id}").text
    assert f'src="/media/{review_video.id}"' in page
    assert f"/thumb/{review_video.id}/0" in page and f"/thumb/{review_video.id}/1" in page
    assert 'value="Option B title"' in page and 'value="How AI agents actually work"' in page
    assert "https://example.org/study" in page and "Example Org" in page
    assert "javascript:alert" not in page.split("evil")[0].rsplit("<a", 1)[-1]  # unsafe href neutralised
    assert "https://pexels.com/v/1" in page and "licensed" in page
    assert "Guardrails (live)" in page and "approval_missing" in page
    assert f"/video/{review_video.id}/approve" in page


def test_unknown_video_404(client):
    assert client.get("/video/999").status_code == 404


# ---------------------------------------------------------------- approve flow
def test_approve_flow(session, client, review_video, thumbs):
    r = client.post(f"/video/{review_video.id}/approve",
                    data={"title": "Option B title", "thumbnail": "1", "comment": "nice"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/video/{review_video.id}"
    assert "Approved with title" in client.get(r.headers["location"]).text
    v = _reload(session, review_video.id)
    assert v.status == VideoStatus.APPROVED and v.title == "Option B title" and v.chosen_thumbnail == thumbs[1]
    d = v.decisions[-1]
    assert d.decision == DecisionType.APPROVED and d.decided_by == ME and d.comment == "nice"
    # flash is shown once
    assert "Approved with title" not in client.get(f"/video/{review_video.id}").text


def test_approve_custom_title_too_long_is_rolled_back(session, client, review_video):
    r = client.post(f"/video/{review_video.id}/approve", data={"custom_title": "x" * 150, "thumbnail": "0"})
    assert r.status_code == 200 and "Blocked by guardrails" in r.text and "title is 150 chars" in r.text
    v = _reload(session, review_video.id)
    assert v.status == VideoStatus.READY_FOR_REVIEW and v.decisions == [] and v.title != "x" * 150


def test_invalid_actions_flash_not_500(session, client, review_video, make_video):
    bad = client.post(f"/video/{review_video.id}/approve", data={"thumbnail": "7"})
    assert bad.status_code == 200 and "unknown thumbnail variant" in bad.text
    approved = make_video(status=VideoStatus.APPROVED)
    session.commit()
    r = client.post(f"/video/{approved.id}/approve", data={})
    assert r.status_code == 200 and "only videos ready for review" in r.text
    r = client.post(f"/video/{approved.id}/copyright", data={"result": "pass"})
    assert r.status_code == 200 and "upload the video privately" in r.text
    r = client.post(f"/video/{approved.id}/signoff", data={})
    assert "health videos only" in r.text


def test_request_changes_and_reject(session, client, review_video, make_video):
    r = client.post(f"/video/{review_video.id}/request-changes", data={"comment": ""})
    assert "say what needs to change" in r.text
    client.post(f"/video/{review_video.id}/request-changes", data={"comment": "tighten the hook"})
    v = _reload(session, review_video.id)
    assert v.status == VideoStatus.CHANGES_REQUESTED and v.decisions[-1].comment == "tighten the hook"
    other = make_video(status=VideoStatus.READY_FOR_REVIEW)
    session.commit()
    client.post(f"/video/{other.id}/reject", data={"comment": "off-topic"})
    assert _reload(session, other.id).status == VideoStatus.REJECTED


def test_set_flags_is_human_and_audited(session, client, make_video):
    v = make_video(status=VideoStatus.DRAFT, made_for_kids=None, contains_synthetic_media=None)
    session.commit()
    r = client.post(f"/video/{v.id}/flags", data={"made_for_kids": "maybe"})
    assert "exactly 'yes' or 'no'" in html.unescape(r.text)
    client.post(f"/video/{v.id}/flags", data={"made_for_kids": "no", "contains_synthetic_media": "yes"})
    v = _reload(session, v.id)
    assert v.made_for_kids is False and v.contains_synthetic_media is True
    log = session.execute(select(AuditLog).where(AuditLog.action == "video.compliance_flags")).scalar_one()
    assert log.actor == ME and log.details["made_for_kids"] == {"old": None, "new": False}
    # locked after approval
    v.status = VideoStatus.APPROVED
    session.commit()
    r = client.post(f"/video/{v.id}/flags", data={"made_for_kids": "yes"})
    assert "request changes first" in r.text and _reload(session, v.id).made_for_kids is False


def test_health_signoff_then_submit(session, client, make_video):
    v = make_video(status=VideoStatus.DRAFT, is_health=True,
                   description="Sources: https://www.who.int/x")
    session.add(SourceCitation(video=v, url="https://www.who.int/x", publisher="WHO", kind=CitationKind.HEALTH_AUTHORITY))
    session.commit()
    r = client.post(f"/video/{v.id}/submit-review", data={})
    assert "health_review_missing" in r.text or "reviewer sign-off" in r.text
    client.post(f"/video/{v.id}/signoff", data={"note": "MD reviewed"})
    v = _reload(session, v.id)
    assert v.reviewer_signoff_by == ME
    client.post(f"/video/{v.id}/submit-review", data={})
    assert _reload(session, v.id).status == VideoStatus.READY_FOR_REVIEW


def test_copyright_confirmation(session, client, make_video):
    v = make_video(status=VideoStatus.UPLOADED_PRIVATE, youtube_video_id="abcdefghijk")
    session.commit()
    r = client.post(f"/video/{v.id}/copyright", data={"result": "pass", "note": "no issues"})
    assert "passed" in r.text
    v = _reload(session, v.id)
    assert v.copyright_check_passed is True and v.copyright_checked_by == ME


# ---------------------------------------------------------------- manual + API publishing via HTTP
def _approve(session, v):
    record_decision(session, v, DecisionType.APPROVED, ME)
    session.commit()


def test_manual_flow_over_http(session, client, review_video, settings):
    _approve(session, review_video)
    vid = review_video.id
    page = client.get(f"/video/{vid}").text
    assert "API audit is pending" in page and "Export for manual upload" in page
    r = client.post(f"/video/{vid}/upload", data={})
    assert "no publisher connected" in r.text
    r = client.post(f"/video/{vid}/export", data={})
    assert "CHECKLIST.md" in r.text
    assert _reload(session, vid).status == VideoStatus.MANUAL_EXPORTED
    pkgs = list((settings.data_dir / "exports").iterdir())
    assert len(pkgs) == 1 and (pkgs[0] / "CHECKLIST.md").exists()
    r = client.post(f"/video/{vid}/record-manual", data={"youtube_id": "bad"})
    assert "is not a YouTube video id" in r.text
    client.post(f"/video/{vid}/record-manual", data={"youtube_id": "https://youtu.be/dQw4w9WgXcQ"})
    assert _reload(session, vid).status == VideoStatus.UPLOADED_PRIVATE
    when_utc = (utcnow() + timedelta(days=3)).replace(second=0, microsecond=0)
    local = utc_to_local(when_utc, "America/New_York").strftime("%Y-%m-%dT%H:%M")
    r = client.post(f"/video/{vid}/manual-schedule", data={"publish_at_local": local})
    assert "copyright" in r.text and _reload(session, vid).status == VideoStatus.UPLOADED_PRIVATE
    client.post(f"/video/{vid}/copyright", data={"result": "pass"})
    r = client.post(f"/video/{vid}/manual-schedule", data={"publish_at_local": local})
    assert "set Visibility -&gt; Schedule" in r.text
    v = _reload(session, vid)
    assert v.status == VideoStatus.SCHEDULED and v.scheduled_publish_at == when_utc
    assert v.publish_jobs[0].status == PublishStatus.MANUAL


def test_api_upload_and_schedule_over_http(session, factory, tmp_path, review_video, monkeypatch):
    monkeypatch.delenv("YTAGENT_DASHBOARD_TOKEN", raising=False)
    s = Settings(approver_name="tester", data_dir=tmp_path / "d", channels_file=tmp_path / "none.yaml",
                 youtube_api_audited=True, _env_file=None)
    fake = FakePublisher()
    app = create_app(factory, s, lambda sess: Publisher(sess, {Platform.YOUTUBE: fake}, s), dashboard_token="")
    c = FormClient(app)
    _approve(session, review_video)
    vid = review_video.id
    r = c.post(f"/video/{vid}/upload", data={})
    assert "Uploaded privately" in r.text and len(fake.uploads) == 1
    v = _reload(session, vid)
    assert v.status == VideoStatus.UPLOADED_PRIVATE and v.youtube_video_id == "yt000000001"
    c.post(f"/video/{vid}/copyright", data={"result": "pass"})
    r = c.post(f"/video/{vid}/schedule", data={"publish_at_local": ""})
    assert "scheduled" in r.text and len(fake.schedules) == 1
    v = _reload(session, vid)
    assert v.status == VideoStatus.SCHEDULED
    assert utc_to_local(v.scheduled_publish_at, "America/New_York").strftime("%H:%M") == "15:00"


def test_guardrail_blocks_upload_over_http(session, factory, tmp_path, make_video, monkeypatch):
    monkeypatch.delenv("YTAGENT_DASHBOARD_TOKEN", raising=False)
    s = Settings(approver_name="tester", data_dir=tmp_path / "d", youtube_api_audited=True, _env_file=None)
    fake = FakePublisher()
    c = FormClient(create_app(factory, s, lambda sess: Publisher(sess, {Platform.YOUTUBE: fake}, s),
                              dashboard_token=""))
    v = make_video(status=VideoStatus.APPROVED)
    session.add(ApprovalDecision(video=v, decision=DecisionType.APPROVED, decided_by=audit.agent("bot")))
    session.commit()
    r = c.post(f"/video/{v.id}/upload", data={})
    assert r.status_code == 200 and "Blocked by guardrails" in r.text and fake.uploads == []


# ---------------------------------------------------------------- files
def test_media_full_and_range(client, review_video, video_file):
    data = video_file.read_bytes()
    r = client.get(f"/media/{review_video.id}")
    assert r.status_code == 200 and r.content == data and r.headers["accept-ranges"] == "bytes"
    assert r.headers["content-type"].startswith("video/mp4")
    r = client.get(f"/media/{review_video.id}", headers={"Range": "bytes=2-5"})
    assert r.status_code == 206 and r.content == data[2:6]
    assert r.headers["content-range"] == f"bytes 2-5/{len(data)}" and r.headers["content-length"] == "4"
    r = client.get(f"/media/{review_video.id}", headers={"Range": "bytes=4-"})
    assert r.status_code == 206 and r.content == data[4:]
    r = client.get(f"/media/{review_video.id}", headers={"Range": "bytes=-3"})
    assert r.status_code == 206 and r.content == data[-3:]
    r = client.get(f"/media/{review_video.id}", headers={"Range": f"bytes={len(data) + 10}-"})
    assert r.status_code == 416


def test_thumbnails_and_restriction_to_registered_files(session, client, review_video, make_video, tmp_path):
    r = client.get(f"/thumb/{review_video.id}/1")
    assert r.status_code == 200 and r.content == b"thumb-bytes-1"
    assert client.get(f"/thumb/{review_video.id}/2").status_code == 404
    assert client.get(f"/thumb/{review_video.id}/-1").status_code == 404
    secret = tmp_path / "secret.txt"
    secret.write_text("top secret", encoding="utf-8")
    for url in ("/media/../secret.txt", f"/media/{review_video.id}/../../secret.txt", "/thumb/1/..%2Fsecret.txt",
                f"/media/{secret}", "/media/999"):
        resp = client.get(url)
        assert resp.status_code in (404, 405, 422) and b"top secret" not in resp.content
    missing = make_video(file_path=str(tmp_path / "gone.mp4"))
    session.commit()
    assert client.get(f"/media/{missing.id}").status_code == 404


def test_captions_vtt(session, client, make_video, tmp_path):
    srt = tmp_path / "c.srt"
    srt.write_text("1\n00:00:01,500 --> 00:00:02,000\nHi\n", encoding="utf-8")
    v = make_video(caption_path=str(srt))
    session.commit()
    r = client.get(f"/captions/{v.id}.vtt")
    assert r.status_code == 200 and r.text.startswith("WEBVTT") and "00:00:01.500 --> 00:00:02.000" in r.text


# ---------------------------------------------------------------- auth
@pytest.fixture
def token_client(factory, settings):
    return TestClient(create_app(factory, settings, dashboard_token=TOKEN))


def test_token_required(token_client, review_video):
    assert token_client.get("/").status_code == 401
    assert token_client.get(f"/media/{review_video.id}").status_code == 401
    assert token_client.get("/?token=wrong").status_code == 401
    r = token_client.get(f"/video/{review_video.id}?token={TOKEN}", follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/video/{review_video.id}"
    assert "httponly" in r.headers["set-cookie"].lower()
    page = token_client.get(r.headers["location"])
    assert page.status_code == 200 and f'name="token" value="{TOKEN}"' in page.text
    assert token_client.get(f"/media/{review_video.id}").status_code == 200


def test_token_from_env(factory, settings, monkeypatch):
    monkeypatch.setenv("YTAGENT_DASHBOARD_TOKEN", TOKEN)
    c = TestClient(create_app(factory, settings))
    assert c.get("/").status_code == 401
    assert c.get(f"/?token={TOKEN}").status_code == 200


def test_post_requires_form_token(session, token_client, review_video):
    token_client.get(f"/?token={TOKEN}")  # cookie set
    r = token_client.post(f"/video/{review_video.id}/reject", data={"comment": "x"})
    assert r.status_code == 403
    r = token_client.post(f"/video/{review_video.id}/reject", data={"comment": "x", "token": "nope"})
    assert r.status_code == 403
    assert _reload(session, review_video.id).status == VideoStatus.READY_FOR_REVIEW
    r = token_client.post(f"/video/{review_video.id}/reject", data={"comment": "x", "token": TOKEN})
    assert r.status_code == 200 and _reload(session, review_video.id).status == VideoStatus.REJECTED


def test_cross_origin_post_refused(session, client, review_video):
    r = client.post(f"/video/{review_video.id}/reject", data={"comment": "x"},
                    headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    assert _reload(session, review_video.id).status == VideoStatus.READY_FOR_REVIEW


def test_security_headers(client):
    r = client.get("/")
    assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
    assert r.headers["x-content-type-options"] == "nosniff"


def test_bind_guard():
    check_bind_allowed("127.0.0.1", None)
    check_bind_allowed("localhost", None)
    check_bind_allowed("::1", None)
    check_bind_allowed("0.0.0.0", "tok")
    with pytest.raises(RuntimeError):
        check_bind_allowed("0.0.0.0", None)
    with pytest.raises(RuntimeError):
        check_bind_allowed("192.168.1.5", "")



# ---------------------------------------------------------------- CSRF without an access token (loopback default)
def test_tokenless_post_needs_csrf_token(session, factory, settings, review_video, monkeypatch):
    monkeypatch.delenv("YTAGENT_DASHBOARD_TOKEN", raising=False)
    app = create_app(factory, settings, dashboard_token="")
    raw = TestClient(app, base_url="http://127.0.0.1:8765")
    page = raw.get(f"/video/{review_video.id}").text
    assert f'name="token" value="{app.state.form_token}"' in page and len(app.state.form_token) >= 32
    r = raw.post(f"/video/{review_video.id}/approve", data={})
    assert r.status_code == 403
    r = raw.post(f"/video/{review_video.id}/approve", data={"token": "guess"})
    assert r.status_code == 403
    assert _reload(session, review_video.id).status == VideoStatus.READY_FOR_REVIEW
    # A second app instance (process) has a different token.
    assert create_app(factory, settings, dashboard_token="").state.form_token != app.state.form_token


def test_opaque_origin_post_refused(session, client, review_video):
    """Sandboxed iframes and data: URLs send ``Origin: null``; that must never pass as same-origin."""
    r = client.post(f"/video/{review_video.id}/approve", data={}, headers={"Origin": "null"})
    assert r.status_code == 403
    r = client.post(f"/video/{review_video.id}/approve", data={}, headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    assert _reload(session, review_video.id).status == VideoStatus.READY_FOR_REVIEW


def test_dns_rebinding_host_refused(session, factory, settings, review_video, monkeypatch):
    monkeypatch.delenv("YTAGENT_DASHBOARD_TOKEN", raising=False)
    app = create_app(factory, settings, dashboard_token="")
    evil = TestClient(app, base_url="http://evil.example:8765")
    assert evil.get("/").status_code == 421
    assert app.state.form_token not in evil.get(f"/video/{review_video.id}").text
    r = evil.post(f"/video/{review_video.id}/approve", data={"token": app.state.form_token},
                  headers={"Origin": "http://evil.example:8765"})
    assert r.status_code == 421
    assert _reload(session, review_video.id).status == VideoStatus.READY_FOR_REVIEW
    for base in ("http://localhost:8765", "http://[::1]:8765", "http://127.0.0.1"):
        assert TestClient(app, base_url=base).get("/").status_code == 200
