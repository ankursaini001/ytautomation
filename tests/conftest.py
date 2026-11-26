"""Shared fixtures: an isolated in-memory DB per test and factories for channels and videos."""

from __future__ import annotations

from pathlib import Path

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from ytagent.db.models import Base, Channel, Video, VideoFormat, VideoStatus


@pytest.fixture
def engine():
    eng = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool, future=True)
    Base.metadata.create_all(eng)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine) -> Session:
    s = sessionmaker(bind=engine, expire_on_commit=False, future=True)()
    yield s
    s.close()


@pytest.fixture
def channel(session) -> Channel:
    ch = Channel(key="ai_tech", name="AI & Tech", niche="ai_tech", timezone="America/New_York",
                 cap_long_per_day=1, cap_shorts_per_day=2, youtube_channel_id="UC_test")
    session.add(ch)
    session.flush()
    return ch


@pytest.fixture
def video_file(tmp_path: Path) -> Path:
    p = tmp_path / "video.mp4"
    p.write_bytes(b"\x00\x00\x00\x18ftypmp42fake")
    return p


@pytest.fixture
def make_video(session, channel, video_file):
    def _make(**kw) -> Video:
        defaults = dict(
            channel=channel, format=VideoFormat.LONG, status=VideoStatus.DRAFT, title="How AI agents actually work",
            description="A plain-English explainer.", file_path=str(video_file), made_for_kids=False,
            contains_synthetic_media=False,
        )
        defaults.update(kw)
        v = Video(**defaults)
        session.add(v)
        session.flush()
        return v

    return _make
