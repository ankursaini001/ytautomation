"""Cross-module wiring: factories, the orchestrator, and Publisher's per-channel client resolution."""

from __future__ import annotations

from datetime import date, datetime, timedelta

import pytest
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from ytagent import audit, factories, orchestrator
from ytagent.config import Settings
from ytagent.db.models import AuditLog, Channel, DecisionType, Platform, PublishStatus, VideoStatus, utcnow
from ytagent.pipeline.states import confirm_copyright_check, record_decision
from ytagent.platforms.base import UploadResult
from ytagent.publishing.publisher import Publisher, PublishError

ME = audit.human("owner")


class MemoryStore:
    def __init__(self, data=None):
        self.data = dict(data or {})

    def get(self, name):
        return self.data.get(name)

    def set(self, name, value):
        self.data[name] = value

    def delete(self, name):
        self.data.pop(name, None)

    def get_json(self, name):
        import json

        raw = self.get(name)
        return json.loads(raw) if raw else None

    def set_json(self, name, value):
        import json

        self.set(name, json.dumps(value))


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=tmp_path, channels_file=tmp_path / "channels.yaml", youtube_api_audited=True,
                    secrets_backend="file", _env_file=None)


@pytest.fixture
def factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


# ---------------------------------------------------------------- factories
def test_youtube_without_token_raises_not_authorized(session, channel, settings):
    from ytagent.platforms.youtube import NotAuthorizedError

    with pytest.raises(NotAuthorizedError, match="ytagent youtube auth ai_tech"):
        factories.youtube_publisher(session, channel, settings, store=MemoryStore())


def test_facebook_factories(channel, settings):
    from ytagent.platforms.facebook import FacebookMetricsSource, FacebookPublisher, FacebookTokenMissing

    assert factories.facebook_publisher(channel, settings, store=MemoryStore()) is None  # no Page configured
    channel.facebook_page_id = "1234"
    with pytest.raises(FacebookTokenMissing):
        factories.facebook_publisher(channel, settings, store=MemoryStore())
    store = MemoryStore({"facebook_page_token_1234": "tok"})
    pub = factories.facebook_publisher(channel, settings, store=store)
    assert isinstance(pub, FacebookPublisher) and pub.client.page_id == "1234"
    assert pub.client.version == settings.meta_graph_version
    assert isinstance(factories.facebook_metrics_source(channel, settings, store=store), FacebookMetricsSource)


def test_metrics_sources_reports_missing_credentials_per_platform(session, channel, settings):
    channel.facebook_page_id = "1234"
    specs = factories.metrics_sources(session, channel, settings, store=MemoryStore())
    assert [s.platform for s in specs] == [Platform.YOUTUBE, Platform.FACEBOOK]
    assert all(s.source is None and s.error for s in specs)
    assert "NotAuthorizedError" in specs[0].error and "FacebookTokenMissing" in specs[1].error


def test_public_source_prefers_api_key_and_falls_back_to_none(session, channel, settings, monkeypatch):
    from ytagent.platforms.youtube import YouTubePublicSource

    assert factories.public_source(session, settings, store=MemoryStore()) is None
    built = {}
    monkeypatch.setattr(YouTubePublicSource, "__init__",
                        lambda self, youtube=None, **kw: built.update(kw) or None)
    keyed = Settings(**{**settings.model_dump(), "youtube_api_key": "KEY"}, _env_file=None)
    src = factories.public_source(session, keyed)
    assert isinstance(src, YouTubePublicSource) and built["api_key"] == "KEY" and built["quota"] is not None


def test_llm_factory_wires_cost_sink(settings, monkeypatch):
    import anthropic

    monkeypatch.setattr(anthropic, "Anthropic", lambda *a, **kw: object())
    llm = factories.llm(settings, channel_id=3)
    assert llm.model == settings.llm_model and llm.usage_sink is not None


def test_secret_store_uses_settings(settings):
    store = factories.secret_store(settings)
    assert store.backend == "file" and store.file_dir == settings.data_dir / "secrets"


# ---------------------------------------------------------------- Publisher resolver + disclosures
class KwYouTube:
    """Mimics YouTubePublisher.schedule's keyword-only disclosure arguments."""

    platform = "youtube"

    def __init__(self):
        self.uploads, self.schedules = [], []

    def upload(self, req):
        self.uploads.append(req)
        return UploadResult("ytid0000001", "private")

    def schedule(self, video_id, publish_at, *, made_for_kids=None, contains_synthetic_media=None):
        self.schedules.append((video_id, publish_at, made_for_kids, contains_synthetic_media))

    def get_status(self, video_id):
        return {"privacyStatus": "public", "uploadStatus": "processed", "publishAt": None}


def _approved(make_video, session, **kw):
    v = make_video(status=VideoStatus.READY_FOR_REVIEW, **kw)
    record_decision(session, v, DecisionType.APPROVED, ME)
    return v


def test_publisher_resolves_clients_per_channel_and_resends_disclosures(session, make_video, settings):
    yt = KwYouTube()
    seen = []

    def resolver(video, platform):
        seen.append((video.channel.key, platform))
        return yt if platform == Platform.YOUTUBE else None

    pub = Publisher(session, {}, settings, resolver=resolver, sleep=lambda s: None)
    v = _approved(make_video, session, contains_synthetic_media=True)
    pub.upload_private(v)
    assert v.status == VideoStatus.UPLOADED_PRIVATE and yt.uploads
    confirm_copyright_check(session, v, ME, True)
    when = utcnow().replace(microsecond=0) + timedelta(days=2)
    res = pub.schedule(v, platforms=[Platform.YOUTUBE], publish_at=when)
    assert res.ok and yt.schedules == [("ytid0000001", when, False, True)]
    assert seen[0] == ("ai_tech", Platform.YOUTUBE)

    v.scheduled_publish_at = utcnow() - timedelta(minutes=1)  # it went live
    for job in v.publish_jobs:
        job.scheduled_for = v.scheduled_publish_at
    out = pub.refresh_status(v)
    assert out.published and v.status == VideoStatus.PUBLISHED


def test_publisher_without_client_names_the_channel(session, make_video, settings):
    pub = Publisher(session, {}, settings, resolver=lambda v, p: None)
    v = _approved(make_video, session)
    with pytest.raises(PublishError, match="ai_tech"):
        pub.upload_private(v)
    assert v.status == VideoStatus.APPROVED  # nothing moved


def test_refresh_reports_resolver_errors(session, make_video, settings):
    from ytagent.platforms.youtube import NotAuthorizedError

    def resolver(video, platform):
        raise NotAuthorizedError("token revoked")

    v = _approved(make_video, session)
    v.status = VideoStatus.SCHEDULED
    v.youtube_video_id = "ytid0000002"
    from ytagent.publishing.publisher import get_or_create_job

    job = get_or_create_job(session, v, Platform.YOUTUBE)
    job.status = PublishStatus.SCHEDULED
    out = Publisher(session, {}, settings, resolver=resolver).refresh_status(v)
    assert "token revoked" in out.errors["youtube"] and v.status == VideoStatus.SCHEDULED


def test_build_publisher_uses_factory_clients_cached_per_channel(session, make_video, settings, monkeypatch):
    yt = KwYouTube()
    built = []
    monkeypatch.setattr(factories, "youtube_publisher",
                        lambda s, ch, st=None, store=None: built.append(ch.key) or yt)
    monkeypatch.setattr(factories, "facebook_publisher", lambda ch, st=None, store=None: None)
    pub = factories.build_publisher(session, settings)
    assert pub.publishers == {} and pub.actor == "agent:publisher"
    v = _approved(make_video, session)
    pub.upload_private(v)
    v2 = _approved(make_video, session, title="Second video")
    assert pub.resolver(v2, Platform.YOUTUBE) is yt
    assert pub.resolver(v2, Platform.FACEBOOK) is None
    assert built == ["ai_tech"]  # one client per channel, reused


# ---------------------------------------------------------------- orchestrator
def test_analytics_window():
    today = date(2026, 11, 24)
    from ytagent.analytics.sync import default_window

    assert orchestrator.analytics_window(Platform.YOUTUBE, None, today) == (date(2026, 10, 26), date(2026, 11, 22))
    assert orchestrator.analytics_window(Platform.YOUTUBE, None, today) == default_window(today)
    assert orchestrator.analytics_window(Platform.FACEBOOK, 7, today) == (date(2026, 11, 18), today)
    with pytest.raises(ValueError):
        orchestrator.analytics_window(Platform.YOUTUBE, 0, today)
    assert orchestrator.default_week_end(today) == date(2026, 11, 22)


def test_select_channels(session, channel):
    assert [c.key for c in orchestrator.select_channels(session)] == ["ai_tech"]
    with pytest.raises(KeyError, match="channels sync"):
        orchestrator.select_channels(session, ["nope"])


def test_sync_analytics_rolls_back_a_failing_platform(factory, settings):
    from ytagent.platforms.base import ChannelMetricRow

    with factory() as s:
        s.add_all([Channel(key="a", name="A", niche="x", youtube_channel_id="UCa"),
                   Channel(key="b", name="B", niche="x", youtube_channel_id="UCb")])
        s.commit()

    class Good:
        platform = "youtube"

        def list_own_videos(self):
            return []

        def fetch_video_metrics(self, start, end, ids):
            return []

        def fetch_channel_metrics(self, start, end):
            return [ChannelMetricRow(start, views=10)]

    class Bad(Good):
        def fetch_channel_metrics(self, start, end):
            raise ValueError("schema changed")

    def sources(s, ch, st):
        return [factories.MetricsSourceSpec(Platform.YOUTUBE, Good() if ch.key == "a" else Bad())]

    outs = orchestrator.sync_analytics(factory, settings, sources_fn=sources, today=date(2026, 11, 24))
    assert [(o.channel_key, o.ok) for o in outs] == [("a", True), ("b", False)]
    assert "schema changed" in outs[1].error
    with factory() as s:
        syncs = s.scalars(select(AuditLog).where(AuditLog.action == "analytics.sync")).all()
        assert len(syncs) == 1  # b's work was rolled back


def test_run_research_reports_channels_missing_from_config(factory, settings):
    settings.channels_file.write_text("channels:\n  - {key: other, name: O, niche: x}\n", encoding="utf-8")
    with factory() as s:
        s.add(Channel(key="a", name="A", niche="x"))
        s.commit()
    outs = orchestrator.run_research(factory, settings, llm_fn=lambda *a, **k: None,
                                     public_fn=lambda *a, **k: None, collector_fn=lambda *a, **k: None)
    assert outs[0].channel_key == "a" and outs[0].error == "not in channels.yaml"


def test_policy_check_orchestration_writes_report(factory, settings):
    from types import SimpleNamespace

    def check(session, *, actor, snapshot_dir):
        assert snapshot_dir == settings.data_dir / "policy_snapshots"
        return SimpleNamespace(checked_at=datetime(2026, 12, 1), changed=[], new=[], unchanged=[], failed=[])

    result, path = orchestrator.policy_check(factory, settings, check_fn=check)
    assert path.name == "policy_check_2026-12-01.md" and path.exists()


def test_schedule_after_manual_youtube_schedule_only_adds_facebook(session, make_video, settings):
    """Manual fallback: the human set YouTube's time in Studio; schedule() must not touch YouTube again and must
    put Facebook on the same slot."""
    from ytagent.publishing.manual_export import record_manual_schedule, record_manual_upload

    class FakeFB:
        platform = "facebook"

        def __init__(self):
            self.uploads = []

        def upload(self, req):
            self.uploads.append(req)
            return UploadResult("fb_123", "scheduled")

    yt, fb = KwYouTube(), FakeFB()
    v = _approved(make_video, session)
    v.channel.facebook_page_id = "999"
    v.status = VideoStatus.MANUAL_EXPORTED
    record_manual_upload(session, v, "dQw4w9WgXcQ", ME)
    confirm_copyright_check(session, v, ME, True)
    when = utcnow().replace(microsecond=0, second=0) + timedelta(days=2)
    record_manual_schedule(session, v, when, ME)

    pub = Publisher(session, {Platform.YOUTUBE: yt, Platform.FACEBOOK: fb}, settings, sleep=lambda s: None)
    res = pub.schedule(v)  # default platforms: YouTube + Facebook
    assert res.ok and yt.schedules == []
    assert [(o.platform, o.skipped) for o in res.outcomes] == [(Platform.YOUTUBE, True), (Platform.FACEBOOK, False)]
    assert fb.uploads[0].publish_at == when and v.facebook_video_id == "fb_123"
    assert {j.platform: j.status for j in v.publish_jobs} == {Platform.YOUTUBE: PublishStatus.MANUAL,
                                                               Platform.FACEBOOK: PublishStatus.SCHEDULED}
