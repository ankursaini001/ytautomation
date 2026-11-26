"""Publish-slot selection.

Slots are wall-clock times in the channel's own timezone (``publish_slots`` in channels.yaml, e.g. ``"15:00"``).
They are converted to naive UTC with :mod:`zoneinfo`, so a 15:00 slot stays at 15:00 local across DST changes.
Every candidate slot is checked against the hard daily cap (:func:`ytagent.guardrails.check_daily_cap`) for
each target platform; the first slot that passes everywhere wins.

Slots are format-specific: ``shorts_publish_slots`` / ``long_publish_slots`` (falling back to ``publish_slots``,
see :meth:`ytagent.config.ChannelConfig.slots_for`). :func:`channel_publish_slots` returns a :class:`ChannelSlots`
list that carries both, and :func:`next_publish_slot` picks the right one from the video's format. A slot instant
already used by another video of the same channel and format is skipped, so five Shorts on a channel with five
Shorts slots land in five different slots of the same day.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent.db.models import Channel, Platform, PublishJob, Video, VideoFormat, VideoStatus, utcnow
from ytagent.guardrails import SLOT_COUNTING_STATUSES, check_daily_cap, effective_caps, slots_used

log = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_SLOTS",
    "ChannelSlots",
    "NoSlotAvailable",
    "channel_publish_slots",
    "local_to_utc",
    "next_publish_slot",
    "parse_slot",
    "to_naive_utc",
    "utc_to_local",
    "video_publish_slots",
]

DEFAULT_SLOTS: tuple[str, ...] = ("15:00",)
_SLOT_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")


class NoSlotAvailable(RuntimeError):
    """No publish slot within the horizon passes the daily cap (or no slots are configured)."""


# ---------------------------------------------------------------- time helpers
def parse_slot(slot: str) -> time:
    """Parse a ``"HH:MM"`` slot string into a :class:`datetime.time`. Raises ``ValueError`` if malformed."""
    m = _SLOT_RE.match(slot or "")
    if not m:
        raise ValueError(f"bad publish slot {slot!r}; expected 'HH:MM'")
    hh, mm = int(m.group(1)), int(m.group(2))
    if not (0 <= hh < 24 and 0 <= mm < 60):
        raise ValueError(f"bad publish slot {slot!r}; hour must be 0-23 and minute 0-59")
    return time(hh, mm)


def to_naive_utc(dt: datetime) -> datetime:
    """Normalise a datetime to naive UTC. Naive input is assumed to already be UTC."""
    if dt.tzinfo is None:
        return dt
    return dt.astimezone(UTC).replace(tzinfo=None)


def local_to_utc(local_naive: datetime, tz: ZoneInfo | str) -> datetime:
    """Interpret a naive wall-clock time in ``tz`` and return naive UTC.

    DST handling: an ambiguous time (autumn fall-back) resolves to its first occurrence; a non-existent time
    (spring-forward gap, e.g. 02:30 on the changeover day) resolves to the same instant as the wall time one
    gap later (02:30 -> 03:30 local), which is what most schedulers do.
    """
    zone = ZoneInfo(tz) if isinstance(tz, str) else tz
    aware = local_naive.replace(tzinfo=zone, fold=0)
    return aware.astimezone(UTC).replace(tzinfo=None)


def utc_to_local(utc_naive: datetime, tz: ZoneInfo | str) -> datetime:
    """Convert naive UTC to an aware datetime in ``tz``."""
    zone = ZoneInfo(tz) if isinstance(tz, str) else tz
    return to_naive_utc(utc_naive).replace(tzinfo=UTC).astimezone(zone)


# ---------------------------------------------------------------- configured slots
class ChannelSlots(list[str]):
    """A channel's general ``publish_slots`` that also knows its format-specific slots.

    It behaves as the plain list of general slots; :func:`next_publish_slot` narrows it with :meth:`for_format`.
    """

    def __init__(self, general: Iterable[str], shorts: Iterable[str] = (), long: Iterable[str] = ()):
        super().__init__(general)
        self.shorts = list(shorts)
        self.long = list(long)

    def for_format(self, is_short: bool) -> list[str]:
        """Format-specific slots, falling back to the general ones."""
        return list((self.shorts if is_short else self.long) or self)


def channel_publish_slots(channel: Channel, channels_file: Path | None = None, *,
                          is_short: bool | None = None) -> list[str]:
    """The channel's publish slots from channels.yaml, falling back to :data:`DEFAULT_SLOTS`.

    With ``is_short`` the format-specific list is returned (``ChannelConfig.slots_for``). Without it the result is
    a :class:`ChannelSlots`: the general ``publish_slots`` carrying the Shorts / long-form slots as well, so
    :func:`next_publish_slot` still uses the right ones for the video's format.

    The DB ``Channel`` row does not mirror publish slots, so they are read from the human-owned config file.
    Any problem reading it (missing file, unknown key, validation error) logs a warning and uses the default.
    """
    try:
        from ytagent.config import get_channel_config

        cfg = get_channel_config(channel.key, channels_file)
        if is_short is not None:
            return cfg.slots_for(is_short) or list(DEFAULT_SLOTS)
        return ChannelSlots(cfg.publish_slots or DEFAULT_SLOTS, cfg.shorts_publish_slots, cfg.long_publish_slots)
    except Exception as exc:  # noqa: BLE001 - config is optional here, the default is safe
        log.warning("could not read publish_slots for channel %r (%s); using %s", channel.key, exc, DEFAULT_SLOTS)
    return list(DEFAULT_SLOTS)


def video_publish_slots(video: Video, channels_file: Path | None = None) -> list[str]:
    """Publish slots for ``video``'s format on its channel."""
    return channel_publish_slots(video.channel, channels_file, is_short=video.format == VideoFormat.SHORT)


# ---------------------------------------------------------------- slot search
def _candidate_slots(
    slot_times: Sequence[time], tz: ZoneInfo, start_day: date, days: int
) -> Iterable[datetime]:
    """Yield naive-UTC instants for each local day/slot in chronological order, without duplicates."""
    seen: set[datetime] = set()
    for offset in range(days):
        day = start_day + timedelta(days=offset)
        instants = sorted({local_to_utc(datetime.combine(day, t), tz) for t in slot_times})
        for inst in instants:
            if inst not in seen:
                seen.add(inst)
                yield inst


def _taken_instants(session: Session, video: Video, platforms: Sequence[Platform]) -> set[datetime]:
    """Instants already used by other videos of the same channel and format on any of ``platforms``."""
    rows = session.execute(
        select(Video.id, PublishJob.scheduled_for, Video.scheduled_publish_at)
        .join(Video, PublishJob.video_id == Video.id)
        .where(
            Video.channel_id == video.channel_id,
            Video.format == video.format,
            PublishJob.platform.in_(list(platforms)),
            PublishJob.status.in_(SLOT_COUNTING_STATUSES),
        )
    ).all()
    taken = {to_naive_utc(job_at or video_at) for vid, job_at, video_at in rows
             if vid != video.id and (job_at or video_at) is not None}
    imported = session.execute(
        select(Video.id, Video.scheduled_publish_at).where(
            Video.channel_id == video.channel_id, Video.format == video.format,
            Video.status == VideoStatus.IMPORTED, Video.scheduled_publish_at.is_not(None),
        )
    ).all()
    taken.update(to_naive_utc(at) for vid, at in imported if vid != video.id)
    return taken


def next_publish_slot(
    session: Session,
    video: Video,
    platform: Platform | Iterable[Platform],
    slots: Sequence[str],
    after_utc: datetime | None = None,
    min_lead: timedelta = timedelta(hours=1),
    horizon_days: int = 30,
    reserved: Iterable[datetime] = (),
) -> datetime:
    """Find the first channel-local publish slot at or after ``after_utc + min_lead`` that passes the daily cap.

    A slot instant already used by another video of the same channel and format is skipped, so a batch of Shorts
    spreads over the day's Shorts slots instead of stacking on the first one.

    Args:
        session: DB session (used to count already-scheduled videos).
        video: the video to place; its channel's timezone and caps apply, and its format selects the cap.
        platform: one platform or several. With several, the slot must pass the cap on every one of them so
            the video goes out at the same time everywhere.
        slots: local ``"HH:MM"`` strings. A :class:`ChannelSlots` (from :func:`channel_publish_slots`) is narrowed
            to the video's format.
        after_utc: earliest reference time (naive UTC or aware). Defaults to now.
        min_lead: minimum time between ``after_utc`` and the slot.
        horizon_days: how many local days to search.
        reserved: instants already promised to other videos of this channel and format but not recorded yet
            (e.g. a table of manual-upload times being built). They are skipped and count toward the daily cap.

    Returns:
        The slot as a naive-UTC datetime.

    Raises:
        NoSlotAvailable: no slots configured, or every slot in the horizon is at the cap.
        ValueError: a slot string is malformed.
    """
    platforms = [platform] if isinstance(platform, Platform) else list(platform)
    if not platforms:
        raise ValueError("at least one platform is required")
    if isinstance(slots, ChannelSlots):
        slots = slots.for_format(video.format == VideoFormat.SHORT)
    slot_times = [parse_slot(s) for s in slots]
    if not slot_times:
        raise NoSlotAvailable(f"no publish slots configured for channel {video.channel.key!r}")

    earliest = to_naive_utc(after_utc or utcnow()) + min_lead
    tz = ZoneInfo(video.channel.timezone or "UTC")
    start_day = utc_to_local(earliest, tz).date()
    held = [to_naive_utc(r) for r in reserved]
    taken = _taken_instants(session, video, platforms) | set(held)
    long_cap, shorts_cap = effective_caps(video.channel)
    cap = long_cap if video.format == VideoFormat.LONG else shorts_cap

    for candidate in _candidate_slots(slot_times, tz, start_day, horizon_days + 1):
        if candidate < earliest or candidate in taken:
            continue
        if held:
            day = utc_to_local(candidate, tz).date()
            held_today = sum(utc_to_local(r, tz).date() == day for r in held)
            if held_today + max(slots_used(session, video, p, candidate) for p in platforms) >= cap:
                continue
        if all(not check_daily_cap(session, video, p, candidate) for p in platforms):
            return candidate
    raise NoSlotAvailable(
        f"no {video.format.value} slot free on {', '.join(p.value for p in platforms)} for channel "
        f"{video.channel.key!r} in the next {horizon_days} days (daily cap reached on every slot)"
    )
