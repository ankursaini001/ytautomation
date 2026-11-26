from datetime import UTC, datetime, timedelta

import pytest

from ytagent.db.models import Platform, PublishJob, PublishStatus, VideoFormat, VideoStatus
from ytagent.publishing.scheduling import (
    NoSlotAvailable,
    channel_publish_slots,
    local_to_utc,
    next_publish_slot,
    parse_slot,
)


def _occupy(session, make_video, when_utc, fmt=VideoFormat.LONG, platform=Platform.YOUTUBE,
            status=PublishStatus.SCHEDULED):
    other = make_video(status=VideoStatus.SCHEDULED, format=fmt, scheduled_publish_at=when_utc)
    session.add(PublishJob(video=other, platform=platform, status=status, scheduled_for=when_utc))
    session.flush()
    return other


def test_first_slot_same_day(session, make_video):
    v = make_video()
    # 12:00 UTC = 07:00 EST; 15:00 EST = 20:00 UTC
    got = next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"], after_utc=datetime(2026, 11, 24, 12, 0))
    assert got == datetime(2026, 11, 24, 20, 0)


def test_min_lead_pushes_to_next_day(session, make_video):
    v = make_video()
    got = next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"], after_utc=datetime(2026, 11, 24, 19, 30))
    assert got == datetime(2026, 11, 25, 20, 0)


def test_multiple_slots_ordered(session, make_video):
    v = make_video(format=VideoFormat.SHORT)
    got = next_publish_slot(session, v, Platform.YOUTUBE, ["18:00", "09:00"], after_utc=datetime(2026, 11, 24, 13, 30))
    assert got == datetime(2026, 11, 24, 23, 0)  # 09:00 EST = 14:00 UTC is inside the 1h lead -> 18:00 EST


def test_dst_spring_forward_keeps_local_wall_time(session, make_video):
    v = make_video()
    # 2026-03-07 16:00 EST is past the slot; next day is the DST switch (EDT = UTC-4)
    got = next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"], after_utc=datetime(2026, 3, 7, 21, 0))
    assert got == datetime(2026, 3, 8, 19, 0)


def test_dst_fall_back_keeps_local_wall_time(session, make_video):
    v = make_video()
    got = next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"], after_utc=datetime(2026, 10, 31, 20, 0))
    assert got == datetime(2026, 11, 1, 20, 0)  # 15:00 EST = 20:00 UTC (was 19:00 UTC the day before)


def test_nonexistent_local_time_shifts_forward():
    # 02:30 doesn't exist on 2026-03-08 in New York -> same instant as 03:30 EDT = 07:30 UTC
    assert local_to_utc(datetime(2026, 3, 8, 2, 30), "America/New_York") == datetime(2026, 3, 8, 7, 30)
    # ambiguous 01:30 on fall-back day -> first occurrence (EDT) = 05:30 UTC
    assert local_to_utc(datetime(2026, 11, 1, 1, 30), "America/New_York") == datetime(2026, 11, 1, 5, 30)


def test_daily_cap_skips_full_day(session, make_video):
    _occupy(session, make_video, datetime(2026, 11, 24, 20, 0))
    v = make_video()
    got = next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"], after_utc=datetime(2026, 11, 24, 12, 0))
    assert got == datetime(2026, 11, 25, 20, 0)


def test_cap_counts_local_day_not_utc_day(session, make_video):
    # 2026-11-25 03:00 UTC is still 2026-11-24 22:00 in New York: that local day is full
    _occupy(session, make_video, datetime(2026, 11, 25, 3, 0))
    v = make_video()
    got = next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"], after_utc=datetime(2026, 11, 24, 12, 0))
    assert got == datetime(2026, 11, 25, 20, 0)


def test_shorts_cap_and_formats_are_separate(session, make_video):
    _occupy(session, make_video, datetime(2026, 11, 24, 14, 0), fmt=VideoFormat.SHORT)
    _occupy(session, make_video, datetime(2026, 11, 24, 17, 0), fmt=VideoFormat.SHORT)
    _occupy(session, make_video, datetime(2026, 11, 24, 20, 0), fmt=VideoFormat.LONG)
    short = make_video(format=VideoFormat.SHORT)
    got = next_publish_slot(session, short, Platform.YOUTUBE, ["09:00", "12:00", "18:00"],
                            after_utc=datetime(2026, 11, 24, 6, 0))
    assert got == datetime(2026, 11, 25, 14, 0)  # cap 2 Shorts/day reached on the 24th
    # a long video ignores Shorts in the count
    long_v = make_video()
    got_long = next_publish_slot(session, long_v, Platform.YOUTUBE, ["10:00"], after_utc=datetime(2026, 11, 25, 6, 0))
    assert got_long == datetime(2026, 11, 25, 15, 0)


def test_cap_is_per_platform_and_multi_platform_needs_all(session, make_video):
    _occupy(session, make_video, datetime(2026, 11, 24, 20, 0), platform=Platform.FACEBOOK)
    v = make_video()
    after = datetime(2026, 11, 24, 12, 0)
    assert next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"], after_utc=after) == datetime(2026, 11, 24, 20, 0)
    both = next_publish_slot(session, v, [Platform.YOUTUBE, Platform.FACEBOOK], ["15:00"], after_utc=after)
    assert both == datetime(2026, 11, 25, 20, 0)


def test_manual_jobs_count_and_pending_jobs_do_not(session, make_video):
    _occupy(session, make_video, datetime(2026, 11, 24, 20, 0), status=PublishStatus.MANUAL)
    _occupy(session, make_video, datetime(2026, 11, 25, 20, 0), status=PublishStatus.PENDING)
    v = make_video()
    got = next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"], after_utc=datetime(2026, 11, 24, 12, 0))
    assert got == datetime(2026, 11, 25, 20, 0)


def test_no_slot_available(session, make_video, channel):
    v = make_video()
    with pytest.raises(NoSlotAvailable):
        next_publish_slot(session, v, Platform.YOUTUBE, [], after_utc=datetime(2026, 11, 24, 12, 0))
    channel.cap_long_per_day = 0
    with pytest.raises(NoSlotAvailable):
        next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"], after_utc=datetime(2026, 11, 24, 12, 0),
                          horizon_days=3)


def test_aware_after_and_custom_lead(session, make_video):

    v = make_video()
    got = next_publish_slot(session, v, Platform.YOUTUBE, ["15:00"],
                            after_utc=datetime(2026, 11, 24, 19, 30, tzinfo=UTC), min_lead=timedelta(0))
    assert got == datetime(2026, 11, 24, 20, 0)


def test_parse_slot_validation():
    assert parse_slot("9:05").hour == 9
    for bad in ("25:00", "12:60", "noon", ""):
        with pytest.raises(ValueError):
            parse_slot(bad)


def test_channel_publish_slots_falls_back(channel, tmp_path):
    assert channel_publish_slots(channel, tmp_path / "missing.yaml") == ["15:00"]
    cfg = tmp_path / "channels.yaml"
    cfg.write_text(
        "channels:\n  - key: ai_tech\n    name: AI\n    niche: ai_tech\n    publish_slots: ['10:00', '18:30']\n",
        encoding="utf-8",
    )
    assert channel_publish_slots(channel, cfg) == ["10:00", "18:30"]
