"""Format-specific publish slots: Shorts and long-form use their own slots, and a day's Shorts spread out."""

from __future__ import annotations

from datetime import datetime

import pytest

from ytagent.db.models import Platform, PublishJob, PublishStatus, VideoFormat, VideoStatus
from ytagent.publishing.scheduling import (
    ChannelSlots,
    channel_publish_slots,
    next_publish_slot,
    utc_to_local,
    video_publish_slots,
)

YAML = """
channels:
  - key: ai_tech
    name: AI
    niche: ai_tech
    timezone: America/New_York
    publish_slots: ["16:00"]
    shorts_publish_slots: ["07:30", "11:30", "15:30", "17:30", "19:00"]
    long_publish_slots: ["09:00"]
"""
AFTER = datetime(2026, 12, 1, 5, 0)  # 00:00 in New York on Tue Dec 1 (EST = UTC-5)


@pytest.fixture
def cfg_file(tmp_path):
    p = tmp_path / "channels.yaml"
    p.write_text(YAML, encoding="utf-8")
    return p


@pytest.fixture
def kids_caps(channel):
    channel.cap_shorts_per_day = 5
    return channel


def _schedule(session, v, when):
    v.status = VideoStatus.SCHEDULED
    v.scheduled_publish_at = when
    session.add(PublishJob(video=v, platform=Platform.YOUTUBE, status=PublishStatus.SCHEDULED, scheduled_for=when))
    session.flush()


def test_channel_slots_carry_every_format(channel, cfg_file):
    slots = channel_publish_slots(channel, cfg_file)
    assert isinstance(slots, ChannelSlots) and slots == ["16:00"]
    assert slots.for_format(True) == ["07:30", "11:30", "15:30", "17:30", "19:00"]
    assert slots.for_format(False) == ["09:00"]
    assert channel_publish_slots(channel, cfg_file, is_short=True)[0] == "07:30"
    assert channel_publish_slots(channel, cfg_file, is_short=False) == ["09:00"]


def test_format_slots_fall_back_to_publish_slots(channel, tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("channels:\n  - key: ai_tech\n    name: AI\n    niche: ai_tech\n    publish_slots: ['10:00']\n",
                 encoding="utf-8")
    assert channel_publish_slots(channel, p, is_short=True) == ["10:00"]
    assert channel_publish_slots(channel, p).for_format(False) == ["10:00"]
    assert channel_publish_slots(channel, tmp_path / "missing.yaml", is_short=True) == ["15:00"]


def test_five_shorts_land_in_five_slots_of_the_same_day(session, make_video, kids_caps, cfg_file):
    placed = []
    for _ in range(5):
        v = make_video(format=VideoFormat.SHORT, status=VideoStatus.UPLOADED_PRIVATE)
        when = next_publish_slot(session, v, Platform.YOUTUBE, channel_publish_slots(v.channel, cfg_file),
                                 after_utc=AFTER)
        _schedule(session, v, when)
        placed.append(when)
    local = [utc_to_local(w, "America/New_York") for w in placed]
    assert {d.date() for d in local} == {datetime(2026, 12, 1).date()}
    assert [f"{d:%H:%M}" for d in local] == ["07:30", "11:30", "15:30", "17:30", "19:00"]
    sixth = make_video(format=VideoFormat.SHORT)
    nxt = utc_to_local(next_publish_slot(session, sixth, Platform.YOUTUBE, video_publish_slots(sixth, cfg_file),
                                         after_utc=AFTER), "America/New_York")
    assert (nxt.day, f"{nxt:%H:%M}") == (2, "07:30")  # cap of 5 reached on Dec 1


def test_long_video_uses_long_slots(session, make_video, kids_caps, cfg_file):
    v = make_video(format=VideoFormat.LONG)
    when = next_publish_slot(session, v, Platform.YOUTUBE, channel_publish_slots(v.channel, cfg_file),
                             after_utc=AFTER)
    assert f"{utc_to_local(when, 'America/New_York'):%H:%M}" == "09:00"


def test_shorts_in_another_format_do_not_block_a_slot(session, make_video, kids_caps, cfg_file):
    other = make_video(format=VideoFormat.LONG)
    _schedule(session, other, datetime(2026, 12, 1, 12, 30))  # 07:30 local, but a long video
    v = make_video(format=VideoFormat.SHORT)
    when = next_publish_slot(session, v, Platform.YOUTUBE, video_publish_slots(v, cfg_file), after_utc=AFTER)
    assert when == datetime(2026, 12, 1, 12, 30)


def test_reserved_times_spread_a_batch_and_respect_the_cap(session, make_video, kids_caps, tmp_path):
    p = tmp_path / "six.yaml"
    p.write_text(YAML.replace('"19:00"]', '"19:00", "20:30"]'), encoding="utf-8")  # 6 slots, cap 5
    held: list[datetime] = []
    for _ in range(6):
        v = make_video(format=VideoFormat.SHORT, status=VideoStatus.APPROVED)
        held.append(next_publish_slot(session, v, Platform.YOUTUBE, video_publish_slots(v, p), after_utc=AFTER,
                                      reserved=held))
    local = [utc_to_local(w, "America/New_York") for w in held]
    assert len(set(held)) == 6
    assert [d.day for d in local] == [1, 1, 1, 1, 1, 2]  # the sixth goes to the next day: cap 5
    assert f"{local[-1]:%H:%M}" == "07:30"


def test_a_video_does_not_block_its_own_slot(session, make_video, kids_caps, cfg_file):
    v = make_video(format=VideoFormat.SHORT, status=VideoStatus.UPLOADED_PRIVATE)
    first = next_publish_slot(session, v, Platform.YOUTUBE, video_publish_slots(v, cfg_file), after_utc=AFTER)
    _schedule(session, v, first)
    again = next_publish_slot(session, v, Platform.YOUTUBE, video_publish_slots(v, cfg_file), after_utc=AFTER)
    assert again == first
