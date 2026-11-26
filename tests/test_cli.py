"""CLI end-to-end tests: a temp SQLite DB (YTAGENT_DATABASE_URL), temp channels.yaml and data dir, no network."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pytest
import respx
from sqlalchemy import select
from sqlalchemy.orm import Session
from test_research_fakes import FakePublicSource, vid
from typer.testing import CliRunner

from ytagent import audit, factories
from ytagent.cli import app
from ytagent.config import get_settings
from ytagent.db.models import (
    AuditLog,
    Channel,
    CostEntry,
    DailyMetric,
    DecisionType,
    PermissionRecord,
    Platform,
    PolicySnapshot,
    PublishJob,
    PublishStatus,
    QuotaUsage,
    SourceCitation,
    Topic,
    Video,
    VideoStatus,
    utcnow,
)
from ytagent.llm import ScriptedLLM
from ytagent.pipeline.states import confirm_copyright_check, record_decision
from ytagent.platforms.base import ChannelMetricRow, PlatformVideo, VideoMetricRow
from ytagent.research.signals import Collector, TrendSignal

CHANNELS_YAML = """
channels:
  - key: ai_tech
    name: "AI & Tech Explained"
    niche: ai_tech
    persona: "A calm, hands-on engineer."
    timezone: America/New_York
    youtube_channel_id: UC_test_channel
    caps: {long_per_day: 1, shorts_per_day: 2}
    publish_slots: ["15:00"]
    research:
      seed_keywords: ["AI agent"]
  - key: space
    name: "Deep Space Daily"
    niche: space
    timezone: America/New_York
    caps: {long_per_day: 1, shorts_per_day: 2}
"""

runner = CliRunner()


@dataclass
class Env:
    tmp: Path
    db_url: str
    data_dir: Path
    channels_file: Path

    def session(self) -> Session:
        from ytagent.db.session import get_engine

        return Session(get_engine(self.db_url), expire_on_commit=False)


@pytest.fixture
def env(tmp_path, monkeypatch) -> Env:
    db_url = f"sqlite:///{(tmp_path / 'cli.db').as_posix()}"
    data_dir = tmp_path / "data"
    channels_file = tmp_path / "channels.yaml"
    channels_file.write_text(CHANNELS_YAML, encoding="utf-8")
    monkeypatch.setenv("YTAGENT_DATABASE_URL", db_url)
    monkeypatch.setenv("YTAGENT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("YTAGENT_CHANNELS_FILE", str(channels_file))
    monkeypatch.setenv("YTAGENT_SECRETS_BACKEND", "file")
    monkeypatch.setenv("YTAGENT_APPROVER_NAME", "tester")
    monkeypatch.setenv("YTAGENT_YOUTUBE_API_AUDITED", "false")
    monkeypatch.delenv("YTAGENT_YOUTUBE_API_KEY", raising=False)
    monkeypatch.delenv("YTAGENT_DASHBOARD_TOKEN", raising=False)
    get_settings.cache_clear()
    yield Env(tmp_path, db_url, data_dir, channels_file)
    get_settings.cache_clear()
    from ytagent.db import session as dbs

    eng = dbs._engines.pop(db_url, None)
    if eng is not None:
        eng.dispose()


def run(*args: str, input: str | None = None):
    return runner.invoke(app, list(args), input=input)


def ok(*args: str, input: str | None = None):
    res = run(*args, input=input)
    assert res.exit_code == 0, f"{args}: exit {res.exit_code}\n{res.output}\n{res.exception!r}"
    return res


@pytest.fixture
def synced(env) -> Env:
    ok("channels", "sync")
    return env


@pytest.fixture
def media(tmp_path) -> Path:
    p = tmp_path / "video.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    return p


def _add_video(media: Path, *extra: str) -> int:
    res = ok("video", "add", str(media), "--channel", "ai_tech", "--title", "How AI agents actually work",
             "--format", "long", "--no-synthetic", "--no-mfk", "--description", "A plain-English explainer.",
             *extra)
    return int(res.output.split("#", 1)[1].split()[0])


# ---------------------------------------------------------------- init / channels
def test_help_runs_without_credentials():
    res = run("--help")
    assert res.exit_code == 0
    assert "publish" in res.output and "research" in res.output


def test_init_creates_db_dirs_and_channels_file(env, monkeypatch):
    target = env.tmp / "new" / "channels.yaml"
    monkeypatch.setenv("YTAGENT_CHANNELS_FILE", str(target))
    get_settings.cache_clear()
    res = ok("init")
    assert target.exists() and "ai_tech" in target.read_text(encoding="utf-8")
    for sub in ("exports", "policy_snapshots", "reports"):
        assert (env.data_dir / sub).is_dir()
    assert "Created" in res.output
    assert "exists" in ok("init").output  # second run leaves the file alone


def test_channels_sync_creates_updates_and_audits(env):
    ok("channels", "sync")
    with env.session() as s:
        rows = {c.key: c for c in s.scalars(select(Channel)).all()}
        assert set(rows) == {"ai_tech", "space"}
        assert rows["ai_tech"].youtube_channel_id == "UC_test_channel"
        assert (rows["ai_tech"].cap_long_per_day, rows["ai_tech"].cap_shorts_per_day) == (1, 2)
        created = s.scalars(select(AuditLog).where(AuditLog.action == "channel.created")).all()
        assert len(created) == 2 and all(a.actor == "human:tester" for a in created)

    env.channels_file.write_text(CHANNELS_YAML.replace("shorts_per_day: 2}\n    publish_slots",
                                                       "shorts_per_day: 3}\n    publish_slots"), encoding="utf-8")
    res = ok("channels", "sync")
    assert "updated ai_tech" in res.output and "unchanged space" in res.output
    with env.session() as s:
        assert s.scalars(select(Channel).where(Channel.key == "ai_tech")).one().cap_shorts_per_day == 3
        upd = s.scalars(select(AuditLog).where(AuditLog.action == "channel.updated")).one()
        assert upd.details["changes"] == {"cap_shorts_per_day": [2, 3]}

    listing = ok("channels", "list").output
    assert "ai_tech" in listing and "shorts=3/day" in listing


def test_channels_sync_warns_about_caps_above_ceiling(env):
    env.channels_file.write_text(CHANNELS_YAML.replace("long_per_day: 1, shorts_per_day: 2}\n    publish_slots",
                                                       "long_per_day: 9, shorts_per_day: 2}\n    publish_slots"),
                                 encoding="utf-8")
    res = ok("channels", "sync")
    assert "clamped" in res.output
    assert "long=4/day" in ok("channels", "list").output


def test_sync_channels_requires_a_human(session):
    from ytagent.channels import sync_channels
    from ytagent.config import ChannelConfig
    from ytagent.guardrails import ProtectedSettingError

    cfg = ChannelConfig(key="x", name="X", niche="x")
    with pytest.raises(ProtectedSettingError):
        sync_channels(session, [cfg], audit.agent("growth"))


def test_missing_channels_file_is_a_friendly_error(env):
    env.channels_file.unlink()
    res = run("channels", "sync")
    assert res.exit_code == 1
    assert "channels.example.yaml" in res.output


# ---------------------------------------------------------------- videos and the manual fallback
def test_video_add_requires_explicit_disclosure_decisions(synced, media):
    res = run("video", "add", str(media), "--channel", "ai_tech", "--title", "T", "--format", "long", "--no-mfk")
    assert res.exit_code == 2  # --synthetic/--no-synthetic is required
    res = run("video", "add", str(media), "--channel", "ai_tech", "--title", "T", "--format", "long",
              "--synthetic")
    assert res.exit_code == 2  # --mfk/--no-mfk is required


def test_video_add_unknown_channel(synced, media):
    res = run("video", "add", str(media), "--channel", "nope", "--title", "T", "--format", "long",
              "--no-synthetic", "--no-mfk")
    assert res.exit_code == 1 and "channels sync" in res.output


def test_full_manual_fallback_flow(synced, media):
    vid_id = _add_video(media, "--tag", "ai", "--tag", "agents")
    with synced.session() as s:
        v = s.get(Video, vid_id)
        assert v.status == VideoStatus.DRAFT and v.made_for_kids is False and v.contains_synthetic_media is False
        assert v.tags == ["ai", "agents"] and v.category_id == "28"
        reg = s.scalars(select(AuditLog).where(AuditLog.action == "video.registered")).one()
        assert reg.actor == "human:tester"

    ok("video", "cite", str(vid_id), "https://example.org/paper", "--kind", "primary", "--publisher", "Example Lab")
    ok("video", "permission", str(vid_id), "--source-url", "https://pexels.com/v/1", "--type", "licensed",
       "--owner", "Pexels")
    ok("video", "submit", str(vid_id))

    # Uploading/exporting before approval is blocked.
    res = run("publish", "export", str(vid_id))
    assert res.exit_code == 1

    with synced.session() as s:  # the human approves in the dashboard
        record_decision(s, s.get(Video, vid_id), DecisionType.APPROVED, audit.human("tester"))
        s.commit()

    res = run("publish", "upload", str(vid_id))
    assert res.exit_code == 1 and "compliance audit" in res.output and "publish export" in res.output

    res = ok("publish", "export", str(vid_id), "--no-copy-media")
    pkg = Path(res.output.split("Package written to ", 1)[1].split("\n")[0].strip())
    assert (pkg / "CHECKLIST.md").exists()

    ok("publish", "record-manual", str(vid_id), "https://youtu.be/dQw4w9WgXcQ")
    # Scheduling before the copyright check is confirmed is blocked by the guardrails.
    when = (datetime.now(ZoneInfo("America/New_York")) + timedelta(days=2)).strftime("%Y-%m-%dT15:00")
    res = run("publish", "manual-schedule", str(vid_id), "--at", when)
    assert res.exit_code == 1 and "copyright_check_pending" in res.output

    ok("publish", "confirm-copyright", str(vid_id), "--passed")
    # The API is unaudited, so `publish schedule` points to the manual path for YouTube.
    res = run("publish", "schedule", str(vid_id))
    assert res.exit_code == 1 and "manual-schedule" in res.output

    ok("publish", "manual-schedule", str(vid_id), "--at", when)
    with synced.session() as s:
        v = s.get(Video, vid_id)
        assert v.status == VideoStatus.SCHEDULED and v.youtube_video_id == "dQw4w9WgXcQ"
        job = s.scalars(select(PublishJob).where(PublishJob.video_id == vid_id)).one()
        assert job.status == PublishStatus.MANUAL and job.manual
        assert len(v.citations) == 1 and len(v.permissions) == 1
    # Already scheduled by hand on YouTube and no Facebook Page: nothing left to schedule.
    assert "already scheduled" in ok("publish", "schedule", str(vid_id)).output
    listing = ok("video", "list", "--status", "scheduled").output
    assert f"#{vid_id}" in listing and "How AI agents" in listing
    assert "No guardrail problems" in ok("video", "show", str(vid_id)).output


def test_submit_blocked_by_guardrails_is_friendly(synced, media):
    vid_id = _add_video(media, "--health")
    res = run("video", "submit", str(vid_id))
    assert res.exit_code == 1
    assert "Blocked by guardrails" in res.output and "health_sources_missing" in res.output
    assert "Traceback" not in res.output


def test_health_signoff_records_named_reviewer(synced, media):
    vid_id = _add_video(media, "--health")
    ok("video", "signoff", str(vid_id), "--reviewer", "Dr Rao")
    with synced.session() as s:
        assert s.get(Video, vid_id).reviewer_signoff_by == "human:Dr Rao"


def test_cite_rejected_after_approval_and_bad_url(synced, media):
    vid_id = _add_video(media)
    assert run("video", "cite", str(vid_id), "javascript:alert(1)", "--kind", "news", "--publisher", "X").exit_code == 1
    ok("video", "submit", str(vid_id))
    with synced.session() as s:
        record_decision(s, s.get(Video, vid_id), DecisionType.APPROVED, audit.human("tester"))
        s.commit()
    res = run("video", "cite", str(vid_id), "https://news.example/a", "--kind", "news", "--publisher", "Reuters")
    assert res.exit_code == 1 and "before approval" in res.output
    with synced.session() as s:
        assert s.scalars(select(SourceCitation)).all() == []


def test_cc_by_permission_needs_attribution(synced, media):
    vid_id = _add_video(media, "--third-party")
    res = run("video", "permission", str(vid_id), "--source-url", "https://x.example/clip", "--type", "cc_by")
    assert res.exit_code == 1 and "attribution" in res.output
    ok("video", "permission", str(vid_id), "--source-url", "https://x.example/clip", "--type", "cc_by",
       "--attribution", "Clip by X (CC BY 4.0)", "--expires", "2030-01-01")
    with synced.session() as s:
        p = s.scalars(select(PermissionRecord)).one()
        assert p.expires_at == datetime(2030, 1, 1)


def test_publish_schedule_through_api(synced, media, monkeypatch):
    """Audited API path: the CLI schedules through Publisher with per-channel clients from the factories."""
    monkeypatch.setenv("YTAGENT_YOUTUBE_API_AUDITED", "true")
    get_settings.cache_clear()
    calls: list = []

    class FakeYT:
        platform = "youtube"

        def schedule(self, vid, when, *, made_for_kids=None, contains_synthetic_media=None):
            calls.append((vid, when, made_for_kids, contains_synthetic_media))

    monkeypatch.setattr(factories, "youtube_publisher", lambda session, ch, settings=None, store=None: FakeYT())
    vid_id = _add_video(media)
    with synced.session() as s:
        v = s.get(Video, vid_id)
        v.status = VideoStatus.READY_FOR_REVIEW
        record_decision(s, v, DecisionType.APPROVED, audit.human("tester"))
        v.status = VideoStatus.UPLOADED_PRIVATE  # as if uploaded privately through the API
        v.youtube_video_id = "abcdefghijk"
        confirm_copyright_check(s, v, audit.human("tester"), True)
        s.commit()
    when = (datetime.now(ZoneInfo("America/New_York")) + timedelta(days=3)).strftime("%Y-%m-%dT15:00")
    res = ok("publish", "schedule", str(vid_id), "--at", when)
    assert "youtube: scheduled" in res.output
    assert calls and calls[0][0] == "abcdefghijk" and calls[0][2:] == (False, False)
    with synced.session() as s:
        assert s.get(Video, vid_id).status == VideoStatus.SCHEDULED


# ---------------------------------------------------------------- ledger and reports
def test_cost_policy_event_and_reports(synced, media):
    ok("cost", "add", "--amount", "12.5", "--category", "server", "--description", "VPS", "--day", "2026-10-03")
    ok("cost", "add", "--amount", "3", "--category", "llm", "--description", "Claude", "--channel", "ai_tech",
       "--day", "2026-10-04", "--ref", "req_1")
    ok("cost", "add", "--amount", "3", "--category", "llm", "--description", "Claude", "--channel", "ai_tech",
       "--day", "2026-10-04", "--ref", "req_1")  # idempotent by ref
    assert run("cost", "add", "--amount", "-1", "--category", "llm", "--description", "x").exit_code == 1
    with synced.session() as s:
        assert len(s.scalars(select(CostEntry)).all()) == 2

    res = ok("policy-event", "add", "--channel", "ai_tech", "--kind", "strike", "--note", "reused clip",
             "--detail", "policy=reused content", "--date", "2026-10-05", "--platform", "youtube")
    assert "Three strikes" in res.output
    assert run("policy-event", "add", "--channel", "ai_tech", "--kind", "nonsense").exit_code == 1
    with synced.session() as s:
        ev = s.scalars(select(AuditLog).where(AuditLog.action == "policy.strike")).one()
        assert ev.actor == "human:tester"

    res = ok("report", "monthly", "--year", "2026", "--month", "10")
    assert any((synced.data_dir / "reports").glob("net_revenue_2026-10_*.md"))
    assert "Written to" in res.output
    res = ok("report", "weekly", "--channel", "ai_tech", "--week-end", "2026-10-10")
    assert any((synced.data_dir / "reports").glob("kpis_ai_tech_2026-10-10.md"))


def test_report_weekly_unknown_channel(synced):
    res = run("report", "weekly", "--channel", "nope")
    assert res.exit_code == 1 and "unknown channel" in res.output


# ---------------------------------------------------------------- credentials
def test_facebook_set_token_stores_secret_not_in_db(synced):
    ok("facebook", "set-token", "123456", "--no-verify", input="PAGE_TOKEN_SECRET\n")
    secret = synced.data_dir / "secrets" / "facebook_page_token_123456.secret"
    assert secret.read_text(encoding="utf-8") == "PAGE_TOKEN_SECRET"
    with synced.session() as s:
        row = s.scalars(select(AuditLog).where(AuditLog.action == "facebook.token_set")).one()
        assert "PAGE_TOKEN_SECRET" not in str(row.details)


@respx.mock
def test_facebook_set_token_verifies_with_graph(synced):
    route = respx.get(url__regex=r"https://graph\.facebook\.com/v[\d.]+/987").mock(
        return_value=httpx.Response(200, json={"id": "987", "name": "My Page"}))
    res = ok("facebook", "set-token", "987", "--token", "tok")
    assert route.called and "My Page" in res.output


@respx.mock
def test_facebook_set_token_bad_token_is_not_stored(synced):
    respx.get(url__regex=r"https://graph\.facebook\.com/.*").mock(return_value=httpx.Response(
        400, json={"error": {"message": "Invalid OAuth access token.", "type": "OAuthException", "code": 190}}))
    res = run("facebook", "set-token", "987", "--token", "bad")
    assert res.exit_code == 1 and "Invalid OAuth" in res.output
    assert not (synced.data_dir / "secrets" / "facebook_page_token_987.secret").exists()


def test_youtube_whoami_without_token_is_friendly(synced):
    res = run("youtube", "whoami", "ai_tech")
    assert res.exit_code == 1
    assert "ytagent youtube auth ai_tech" in res.output and "Traceback" not in res.output


def test_youtube_quota_reports_today(synced):
    from ytagent.platforms.youtube import pacific_date

    with synced.session() as s:
        s.add_all([QuotaUsage(day_pt=pacific_date(), operation="videos.insert", units=1600),
                   QuotaUsage(day_pt=pacific_date(), operation="videos.list", units=1)])
        s.commit()
    res = ok("youtube", "quota")
    assert "1 of 10000 units used" in res.output and "videos.insert" in res.output
    assert "manual fallback" in res.output


# ---------------------------------------------------------------- analytics
class FakeMetrics:
    platform = "youtube"

    def list_own_videos(self):
        return [PlatformVideo("yt_own_0001", "An older upload", datetime(2026, 9, 1), 600.0, False, "public")]

    def fetch_video_metrics(self, start, end, video_ids):
        return [VideoMetricRow("yt_own_0001", start, views=100, ctr=0.05)]

    def fetch_channel_metrics(self, start, end):
        return [ChannelMetricRow(start, views=150)]


def test_analytics_sync_uses_factory_sources_and_isolates_failures(synced, monkeypatch):
    def sources(session, channel, settings):
        if channel.key == "ai_tech":
            return [factories.MetricsSourceSpec(Platform.YOUTUBE, FakeMetrics())]
        return [factories.MetricsSourceSpec(Platform.FACEBOOK, error="FacebookTokenMissing: connect the Page")]

    monkeypatch.setattr(factories, "metrics_sources", sources)
    res = run("analytics", "sync", "--days", "7")
    assert res.exit_code == 1  # space/facebook failed ...
    assert "ai_tech/youtube: " in res.output and "1 new videos" in res.output  # ... but ai_tech synced
    assert "space/facebook: FAILED" in res.output
    with synced.session() as s:
        v = s.scalars(select(Video).where(Video.youtube_video_id == "yt_own_0001")).one()
        assert v.status == VideoStatus.IMPORTED
        assert s.scalars(select(DailyMetric)).one().views == 100


def test_import_facebook_csv(synced, tmp_path):
    csv = tmp_path / "earnings.csv"
    csv.write_text("Date,Earnings (USD)\n2026-10-01,1.25\n2026-10-02,2.00\n", encoding="utf-8")
    res = ok("analytics", "import-facebook-csv", str(csv), "--channel", "ai_tech")
    assert "Imported 2 rows" in res.output and "no facebook_page_id" in res.output


# ---------------------------------------------------------------- research
VID = "AbCdEfGhIjK"
INSIGHT = {
    "comment_themes": ["asks for a part 2"],
    "why_it_performs": {"packaging": "Concrete promise", "hook": "Result first", "timing": "Launch day",
                        "audience": "Developers", "summary": "A clear promise delivered fast."},
    "brief": {"working_title": "What AI agents still can't do", "angle": "Failure cases",
              "differentiation": "Tests failure modes", "title_options": ["A", "B", "C"],
              "hook": "Three of five agents failed.", "outline": ["Setup", "Tests"],
              "claims_to_verify": [], "suggested_sources": []},
    "risk_notes": "",
}


def test_research_url_and_save(synced, monkeypatch):
    from ytagent.research.url_analyzer import LLM_PURPOSE

    fake = FakePublicSource(details=[vid(VID, title="I tested 5 AI agents", views=500_000,
                                         published_at=utcnow() - timedelta(days=5))],
                            subscribers={"UC_other": 20_000}, comments={VID: ["part 2 please"]})
    monkeypatch.setattr(factories, "public_source", lambda session=None, settings=None, **kw: fake)
    monkeypatch.setattr(factories, "llm", lambda settings=None, **kw: ScriptedLLM({LLM_PURPOSE: INSIGHT}))
    res = ok("research", "url", f"https://youtu.be/{VID}", "--channel", "ai_tech", "--save")
    assert "What AI agents still can't do" in res.output and "Saved as topic" in res.output
    assert not any(c[0] == "download" for c in fake.calls)
    with synced.session() as s:
        assert s.scalars(select(Topic)).one().origin_ref.endswith(VID)


def test_research_url_without_youtube_access(synced, monkeypatch):
    monkeypatch.setattr(factories, "public_source", lambda session=None, settings=None, **kw: None)
    res = run("research", "url", f"https://youtu.be/{VID}")
    assert res.exit_code == 1 and "YTAGENT_YOUTUBE_API_KEY" in res.output


def test_research_url_invalid(synced, monkeypatch):
    monkeypatch.setattr(factories, "public_source", lambda session=None, settings=None, **kw: FakePublicSource())
    monkeypatch.setattr(factories, "llm", lambda settings=None, **kw: ScriptedLLM())
    res = run("research", "url", "https://vimeo.com/123")
    assert res.exit_code == 1 and "Error" in res.output


class StaticSource:
    name = "static"

    def collect(self, cfg, now, warn):
        return [TrendSignal(source="google_news", title="Lab releases open-weights reasoning model",
                            url="https://news.example/1", metric=1.0, metric_name="news_article",
                            published_at=now - timedelta(days=1))]


def test_research_run_and_backlog(synced, monkeypatch):
    from ytagent.research.backlog import LLM_PURPOSE

    draft = {"topics": [dict(title="Open-weights reasoning models explained", category="llm_news",
                             angle="Run it locally", hook="It runs on a laptop.",
                             title_options=["A", "B", "C"], evergreen=0.7, fit=0.9, risk_notes="",
                             signal_indexes=[0], search_query="open weights reasoning model")]}
    monkeypatch.setattr(factories, "public_source", lambda session=None, settings=None, **kw: None)
    monkeypatch.setattr(factories, "research_collector", lambda settings=None, **kw: Collector([StaticSource()]))
    monkeypatch.setattr(factories, "llm", lambda settings=None, **kw: ScriptedLLM({LLM_PURPOSE: draft}))
    res = ok("research", "run", "--channel", "ai_tech")
    assert "1 new topics" in res.output and "Open-weights reasoning models explained" in res.output
    res = ok("research", "backlog", "--channel", "ai_tech")
    assert "Open-weights reasoning models explained" in res.output


# ---------------------------------------------------------------- policy check
@respx.mock
def test_policy_check_command(synced, monkeypatch):
    from ytagent import policy_watch

    pages = [policy_watch.PolicyPage("p1", "Page one", "https://policy.example/one", "youtube"),
             policy_watch.PolicyPage("p2", "Page two", "https://policy.example/two", "meta")]
    monkeypatch.setattr(policy_watch, "load_policy_pages", lambda path=None: pages)
    body = "<html><body><main><p>" + "Rule text. " * 40 + "</p></main></body></html>"
    respx.get("https://policy.example/one").mock(return_value=httpx.Response(200, text=body))
    respx.get("https://policy.example/two").mock(return_value=httpx.Response(404))
    res = ok("policy", "check")
    assert "baseline: Page one" in res.output and "could not check: Page two" in res.output
    with synced.session() as s:
        assert len(s.scalars(select(PolicySnapshot)).all()) == 1
    assert any((synced.data_dir / "reports").glob("policy_check_*.md"))


def test_publish_refresh_no_scheduled_videos(synced):
    assert "No scheduled videos" in ok("publish", "refresh").output


def test_date_parsing_errors_are_friendly(synced):
    res = run("cost", "add", "--amount", "1", "--category", "tool", "--description", "x", "--day", "03/10/2026")
    assert res.exit_code == 1 and "YYYY-MM-DD" in res.output
    assert date.fromisoformat("2026-10-03")
