import json
from datetime import timedelta
from pathlib import Path

import pytest

from ytagent import audit
from ytagent.db.models import (
    CitationKind,
    DecisionType,
    Platform,
    PublishJob,
    PublishStatus,
    SourceCitation,
    VideoFormat,
    VideoStatus,
    utcnow,
)
from ytagent.guardrails import GuardrailViolation
from ytagent.pipeline.states import InvalidTransition, confirm_copyright_check, record_decision
from ytagent.publishing.checklists import MFK_NO, MFK_YES, studio_checklist
from ytagent.publishing.manual_export import (
    export_manual_package,
    parse_youtube_video_id,
    record_manual_schedule,
    record_manual_upload,
)

ME = audit.human("owner")
BOT = audit.agent("publisher")


@pytest.fixture
def approved(session, make_video, tmp_path):
    def _make(**kw):
        t1, t2 = tmp_path / "a.png", tmp_path / "b.jpg"
        t1.write_bytes(b"png")
        t2.write_bytes(b"jpg")
        cap = tmp_path / "subs.srt"
        cap.write_text("1\n00:00:00,000 --> 00:00:02,000\nHello\n", encoding="utf-8")
        defaults = dict(status=VideoStatus.READY_FOR_REVIEW, thumbnail_paths=[str(t1), str(t2)],
                        caption_path=str(cap), tags=["ai agents", "claude"], playlist_id="PLseries",
                        description="Explainer.\nSources: https://example.org/paper")
        defaults.update(kw)
        v = make_video(**defaults)
        record_decision(session, v, DecisionType.APPROVED, ME, chosen_thumbnail=str(t2), chosen_title="Agents, explained")
        return v
    return _make


def test_export_requires_approval(session, make_video, tmp_path):
    v = make_video(status=VideoStatus.READY_FOR_REVIEW)
    with pytest.raises(InvalidTransition):
        export_manual_package(session, v, tmp_path / "out", BOT, slots=["15:00"])


def test_export_blocks_on_content_guardrails(session, approved, tmp_path):
    v = approved()
    v.contains_synthetic_media = None
    with pytest.raises(GuardrailViolation, match="synthetic"):
        export_manual_package(session, v, tmp_path / "out", BOT, slots=["15:00"])
    assert v.status == VideoStatus.APPROVED and not (tmp_path / "out").exists()


def test_export_package_contents_and_state(session, approved, tmp_path):
    v = approved(contains_synthetic_media=True)
    session.add(SourceCitation(video=v, url="https://example.org/paper", publisher="Example", kind=CitationKind.PRIMARY))
    session.flush()
    pkg = export_manual_package(session, v, tmp_path / "out", BOT, slots=["15:00"])
    names = {p.name for p in pkg.iterdir()}
    assert {"title.txt", "description.txt", "tags.txt", "metadata.json", "CHECKLIST.md", "video.mp4",
            "captions.en.srt", "thumbnail.jpg", "thumbnail_variant_1.png", "thumbnail_variant_2.jpg"} <= names
    assert (pkg / "title.txt").read_text(encoding="utf-8").strip() == "Agents, explained"
    assert (pkg / "tags.txt").read_text(encoding="utf-8").strip() == "ai agents, claude"
    assert "https://example.org/paper" in (pkg / "description.txt").read_text(encoding="utf-8")
    assert (pkg / "thumbnail.jpg").read_bytes() == b"jpg"  # the chosen variant
    assert (pkg / "video.mp4").read_bytes() == Path(v.file_path).read_bytes()

    meta = json.loads((pkg / "metadata.json").read_text(encoding="utf-8"))
    assert meta["made_for_kids"] == "no" and meta["contains_synthetic_media"] == "yes"
    assert meta["category_id"] == "28" and meta["language"] == "en" and meta["playlist_id"] == "PLseries"
    assert meta["suggested_publish_slot"]["utc"].endswith("Z")
    assert meta["suggested_publish_slot"]["timezone"] == "America/New_York"
    assert meta["sources"][0]["url"] == "https://example.org/paper"

    checklist = (pkg / "CHECKLIST.md").read_text(encoding="utf-8")
    assert "**Private**" in checklist
    assert f'"{MFK_NO}"' in checklist and "Made for Kids = no" in checklist
    assert '"Altered or synthetic content" = yes' in checklist
    assert f"ytagent publish record-manual {v.id} <youtube_id>" in checklist
    assert "copyright" in checklist.lower() and "Checks" in checklist
    assert "captions.en.srt" in checklist and "PLseries" in checklist
    assert "End screen" in checklist and "Pinned comment" in checklist
    order = [checklist.index(s) for s in ("**Private**", "Checks", "record-manual", "confirm the copyright", "record the manual schedule")]
    assert order == sorted(order)

    assert v.status == VideoStatus.MANUAL_EXPORTED
    job = v.publish_jobs[0]
    assert job.platform == Platform.YOUTUBE and job.manual and job.status == PublishStatus.PENDING


def test_export_without_media_copy_and_reexport(session, approved, tmp_path):
    v = approved()
    pkg = export_manual_package(session, v, tmp_path / "out", BOT, copy_media=False, slots=["15:00"])
    assert not (pkg / "video.mp4").exists()
    assert (pkg / "MEDIA_PATH.txt").read_text(encoding="utf-8").strip().endswith("video.mp4")
    assert json.loads((pkg / "metadata.json").read_text(encoding="utf-8"))["media"]["copied"] is False
    pkg2 = export_manual_package(session, v, tmp_path / "out", BOT, slots=["15:00"])
    assert pkg2 == pkg and (pkg / "video.mp4").exists() and not (pkg / "MEDIA_PATH.txt").exists()
    assert len(v.publish_jobs) == 1


def test_export_refuses_foreign_dir(session, approved, tmp_path):
    v = approved()
    out = tmp_path / "out"
    foreign = out / f"video_{v.id:05d}_agents-explained"
    foreign.mkdir(parents=True)
    (foreign / "precious.txt").write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        export_manual_package(session, v, out, BOT, slots=["15:00"])
    assert (foreign / "precious.txt").exists()


def test_mfk_yes_wording(session, approved, channel, tmp_path):
    channel.made_for_kids = True
    v = approved(made_for_kids=True)
    pkg = export_manual_package(session, v, tmp_path / "out", BOT, slots=["15:00"])
    text = (pkg / "CHECKLIST.md").read_text(encoding="utf-8")
    assert f'"{MFK_YES}"' in text and "Made for Kids = yes" in text


@pytest.mark.parametrize("raw,expected", [
    ("dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=3", "dQw4w9WgXcQ"),
    ("https://youtu.be/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ("https://studio.youtube.com/video/dQw4w9WgXcQ/edit", "dQw4w9WgXcQ"),
])
def test_parse_youtube_id(raw, expected):
    assert parse_youtube_video_id(raw) == expected


@pytest.mark.parametrize("bad", ["short", "dQw4w9WgXcQX", "dQw4w9WgXc!", "", "https://example.com/x"])
def test_parse_youtube_id_rejects(bad):
    with pytest.raises(ValueError):
        parse_youtube_video_id(bad)


def _exported(session, approved, tmp_path, **kw):
    v = approved(**kw)
    export_manual_package(session, v, tmp_path / "out", BOT, slots=["15:00"])
    return v


def test_record_manual_upload(session, approved, tmp_path):
    v = _exported(session, approved, tmp_path)
    with pytest.raises(InvalidTransition):
        record_manual_upload(session, v, "dQw4w9WgXcQ", BOT)  # must be a human
    with pytest.raises(ValueError):
        record_manual_upload(session, v, "nope", ME)
    job = record_manual_upload(session, v, "https://youtu.be/dQw4w9WgXcQ", ME)
    assert v.youtube_video_id == "dQw4w9WgXcQ" and v.status == VideoStatus.UPLOADED_PRIVATE
    assert job.status == PublishStatus.UPLOADED and job.platform_video_id == "dQw4w9WgXcQ" and job.manual


def test_record_manual_upload_requires_export_and_unique_id(session, approved, tmp_path):
    v1 = _exported(session, approved, tmp_path)
    record_manual_upload(session, v1, "dQw4w9WgXcQ", ME)
    v2 = approved()
    with pytest.raises(InvalidTransition, match="export"):
        record_manual_upload(session, v2, "aaaaaaaaaaa", ME)
    export_manual_package(session, v2, tmp_path / "out2", BOT, slots=["15:00"])
    with pytest.raises(ValueError, match="already recorded"):
        record_manual_upload(session, v2, "dQw4w9WgXcQ", ME)


def test_record_manual_schedule(session, approved, tmp_path):
    v = _exported(session, approved, tmp_path)
    record_manual_upload(session, v, "dQw4w9WgXcQ", ME)
    when = (utcnow() + timedelta(days=2)).replace(microsecond=0)
    with pytest.raises(GuardrailViolation, match="copyright"):
        record_manual_schedule(session, v, when, ME)
    confirm_copyright_check(session, v, ME, passed=True)
    with pytest.raises(InvalidTransition):
        record_manual_schedule(session, v, when, BOT)
    with pytest.raises(ValueError, match="future"):
        record_manual_schedule(session, v, utcnow() + timedelta(minutes=1), ME)
    job = record_manual_schedule(session, v, when, ME)
    assert job.status == PublishStatus.MANUAL and job.scheduled_for == when
    assert v.status == VideoStatus.SCHEDULED and v.scheduled_publish_at == when
    # re-recording moves the time
    later = when + timedelta(days=1)
    record_manual_schedule(session, v, later, ME)
    assert job.scheduled_for == later and v.scheduled_publish_at == later


def test_record_manual_schedule_respects_daily_cap(session, approved, make_video, tmp_path):
    when = (utcnow() + timedelta(days=2)).replace(microsecond=0)
    other = make_video(status=VideoStatus.SCHEDULED, scheduled_publish_at=when)
    session.add(PublishJob(video=other, platform=Platform.YOUTUBE, status=PublishStatus.SCHEDULED, scheduled_for=when))
    v = _exported(session, approved, tmp_path)
    record_manual_upload(session, v, "dQw4w9WgXcQ", ME)
    confirm_copyright_check(session, v, ME, passed=True)
    with pytest.raises(GuardrailViolation, match="daily_cap_reached|already"):
        record_manual_schedule(session, v, when + timedelta(minutes=30), ME)
    assert v.status == VideoStatus.UPLOADED_PRIVATE


def test_studio_checklist_for_short_links_parent(session, make_video):
    parent = make_video(youtube_video_id="PARENT00001", title="The long one")
    short = make_video(format=VideoFormat.SHORT, parent_video_id=parent.id, youtube_video_id="SHORT000001",
                       contains_synthetic_media=True)
    md = studio_checklist(short, parent)
    assert "Related video" in md and "https://youtu.be/PARENT00001" in md
    assert "studio.youtube.com/video/SHORT000001/edit" in md
    assert "Pinned comment" in md and "Altered or synthetic content" in md and MFK_NO in md
    long_md = studio_checklist(parent)
    assert "End screen" in long_md
