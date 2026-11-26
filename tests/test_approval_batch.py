"""Batch review page for code-made videos: cards, approve-selected (one human decision each), CSRF, redirects."""

from __future__ import annotations

import html
from datetime import date

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import sessionmaker

from ytagent.approval.web import _safe_back, create_app
from ytagent.config import Settings
from ytagent.db.models import (
    ApprovalDecision,
    Channel,
    ProductionItem,
    ProductionStatus,
    Video,
    VideoFormat,
    VideoStatus,
)

DAY = date(2026, 12, 1)


class FormClient(TestClient):
    def __init__(self, app, **kw):
        kw.setdefault("base_url", "http://127.0.0.1:8765")
        super().__init__(app, **kw)

    def post(self, url, *args, data=None, **kw):
        data = dict(data or {})
        data.setdefault("token", self.app.state.form_token)
        return super().post(url, *args, data=data, **kw)


@pytest.fixture
def factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@pytest.fixture
def client(factory, tmp_path, monkeypatch):
    monkeypatch.delenv("YTAGENT_DASHBOARD_TOKEN", raising=False)
    s = Settings(approver_name="tester", data_dir=tmp_path / "data", channels_file=tmp_path / "none.yaml",
                 _env_file=None)
    return FormClient(create_app(factory, s, dashboard_token=""))


@pytest.fixture
def made(factory, tmp_path):
    """Three Shorts for DAY, one for the next day and a compilation, all READY_FOR_REVIEW."""
    with factory() as s:
        ch = Channel(key="sensory_kids", name="Satisfying Sensory Play", niche="kids", timezone="America/New_York",
                     made_for_kids=True, cap_shorts_per_day=5)
        s.add(ch)
        ids = []
        rows = [(DAY, i, VideoFormat.SHORT) for i in range(3)] + [(date(2026, 12, 2), 0, VideoFormat.SHORT),
                                                                   (date(2026, 11, 29), None, VideoFormat.LONG)]
        for n, (day, slot, fmt) in enumerate(rows):
            f = tmp_path / f"v{n}.mp4"
            f.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
            thumbs = []
            if fmt == VideoFormat.LONG:
                t = tmp_path / "thumb.png"
                t.write_bytes(b"png")
                thumbs = [str(t)]
            v = Video(channel=ch, format=fmt, status=VideoStatus.READY_FOR_REVIEW, title=f"Which Color Wins? #{n}",
                      title_options=[f"Which Color Wins? #{n}", f"Blue Wins the Jar #{n}"],
                      description=f"Calm balls fill the jar.\nSeries: Ball Multiply, episode {n + 1}",
                      tags=["satisfying", f"ball multiply {n}"],
                      file_path=str(f), made_for_kids=True, contains_synthetic_media=False, duration_s=40.0,
                      thumbnail_paths=thumbs, chosen_thumbnail=thumbs[0] if thumbs else None)
            item = ProductionItem(
                channel=ch, video=v, format=fmt, status=ProductionStatus.READY,
                template="compilation" if fmt == VideoFormat.LONG else "ball_multiply",
                series="Ball Multiply", episode=n + 1, plan_date=day, slot_index=slot, video_path=str(f),
                qa_passed=True, outcome={"answer_text": "Blue wins!", "winner_color": "blue"},
                qa={"passed": True, "findings": [{"code": "loudness", "severity": "warning",
                                                  "message": "slightly quiet", "t": None}]},
                scene_spec={"palette": {"name": "ocean", "colors": ["#3D8BFF", "#FFD23F", "bad"]},
                            "hook": {"question": "Which color escapes first?"}, "duration_s": 40.0},
                chapters=[[0.0, "Intro"], [65.0, "Ball Multiply #1"]] if fmt == VideoFormat.LONG else [],
            )
            s.add_all([v, item])
            s.flush()
            ids.append(v.id)
        s.commit()
        return ids


def test_batch_page_shows_the_days_cards_and_compilations(client, made):
    r = client.get("/batch")
    assert r.status_code == 200
    body = html.unescape(r.text)
    for vid in made[:3]:
        assert f'src="/media/{vid}"' in body and f'name="title_{vid}"' in body
    assert f'src="/media/{made[3]}"' not in body  # another day
    assert "Dec 2 (1)" in body  # day switcher
    assert "Which color escapes first?" in body and "Blue wins!" in body and "ocean" in body
    assert "background:#3D8BFF" in body and "background:bad" not in body
    assert "slightly quiet" in body and "Made for Kids" in body and "Approve selected" in body
    assert f'poster="/thumb/{made[4]}/0"' in body and "1:05" in body and "Weekly compilations" in body
    # a batch approval covers everything that is uploaded: the description and tags are on the card
    assert "Calm balls fill the jar.\nSeries: Ball Multiply, episode 1" in body and "ball multiply 2" in body
    assert body.count("uploaded exactly as shown") == 4  # three Shorts of the day + the compilation
    other = client.get("/batch?day=2026-12-02")
    assert f'src="/media/{made[3]}"' in other.text and f'src="/media/{made[0]}"' not in other.text
    assert client.get("/batch?day=yesterday").status_code == 400
    assert client.get("/batch?channel=nope").status_code == 200


def test_queue_links_to_batch(client, made):
    r = client.get("/")
    assert 'href="/batch"' in r.text and "5 waiting" in r.text


def test_approve_selected_records_one_human_decision_each(client, made, factory):
    a, b, c = made[:3]
    r = client.post("/batch/approve", data={"video_id": [str(a), str(b)], f"title_{a}": "Blue Wins the Jar #0",
                                            "back": f"/batch?day={DAY.isoformat()}"}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == f"/batch?day={DAY.isoformat()}"
    with factory() as s:
        va, vb, vc = (s.get(Video, i) for i in (a, b, c))
        assert va.status == vb.status == VideoStatus.APPROVED and vc.status == VideoStatus.READY_FOR_REVIEW
        assert va.title == "Blue Wins the Jar #0" and vb.title == "Which Color Wins? #1"
        decisions = s.scalars(select(ApprovalDecision)).all()
        assert sorted(d.video_id for d in decisions) == [a, b]
        assert all(d.decided_by == "human:tester" for d in decisions)
    assert "Approved 2 video(s)" in html.unescape(client.get("/batch").text)


def test_approve_single_card_and_title_must_be_an_option(client, made, factory):
    a, b = made[:2]
    client.post("/batch/approve", data={"only": str(b), "video_id": [str(a)]}, follow_redirects=False)
    client.post("/batch/approve", data={"only": str(a), f"title_{a}": "Something Else Entirely"},
                follow_redirects=False)
    with factory() as s:
        assert s.get(Video, b).status == VideoStatus.APPROVED
        assert s.get(Video, a).status == VideoStatus.READY_FOR_REVIEW  # not one of its options
    page = html.unescape(client.get("/batch").text)
    assert "not one of the video's options" in page


def test_compilation_approval_keeps_its_thumbnail(client, made, factory):
    comp = made[4]
    client.post("/batch/approve", data={"video_id": [str(comp)]}, follow_redirects=False)
    with factory() as s:
        v = s.get(Video, comp)
        assert v.status == VideoStatus.APPROVED and v.chosen_thumbnail == v.thumbnail_paths[0]


def test_batch_approve_needs_csrf_token_and_same_origin(client, made, factory):
    a = made[0]
    assert client.post("/batch/approve", data={"video_id": [str(a)], "token": "wrong"}).status_code == 403
    r = client.post("/batch/approve", data={"video_id": [str(a)]}, headers={"Origin": "http://evil.example"})
    assert r.status_code == 403
    with factory() as s:
        assert s.get(Video, a).status == VideoStatus.READY_FOR_REVIEW


def test_nothing_selected_and_bad_ids(client, made):
    r = client.post("/batch/approve", data={}, follow_redirects=False)
    assert r.status_code == 303 and r.headers["location"] == "/batch"
    assert client.post("/batch/approve", data={"video_id": ["x"]}, follow_redirects=False).status_code == 303


def test_reject_and_request_changes_return_to_batch(client, made, factory):
    a, b = made[:2]
    back = f"/batch?day={DAY.isoformat()}"
    r = client.post(f"/video/{a}/reject", data={"comment": "too fast", "back": back}, follow_redirects=False)
    assert r.headers["location"] == back
    r = client.post(f"/video/{b}/request-changes", data={"comment": "calmer music", "back": "https://evil.example"},
                    follow_redirects=False)
    assert r.headers["location"] == f"/video/{b}"  # never an open redirect
    with factory() as s:
        assert s.get(Video, a).status == VideoStatus.REJECTED
        assert s.get(Video, b).status == VideoStatus.CHANGES_REQUESTED


def test_safe_back():
    assert _safe_back("/batch") == "/batch" and _safe_back("/batch?day=2026-12-01") == "/batch?day=2026-12-01"
    for bad in ("", "https://x.example/batch", "//evil", "/batch?x=//evil", "/video/1", "/batchy"):
        assert _safe_back(bad) is None


def test_keyframe_poster_serves_only_registered_pngs(client, made, factory, tmp_path):
    a = made[0]
    png = tmp_path / "key_0.png"
    png.write_bytes(b"\x89PNG fake")
    with factory() as s:
        item = s.scalars(select(ProductionItem).where(ProductionItem.video_id == a)).one()
        item.stats = {"keyframes": [str(tmp_path / "secret.txt"), str(png)]}
        s.commit()
    assert f'poster="/keyframe/{a}"' in client.get("/batch").text
    r = client.get(f"/keyframe/{a}")
    assert r.status_code == 200 and r.content == b"\x89PNG fake"
    assert client.get(f"/keyframe/{made[1]}").status_code == 404
