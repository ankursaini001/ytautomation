"""Mirror ``config/channels.yaml`` into ``Channel`` rows.

channels.yaml is human-owned: it holds the protected settings (daily caps, Made for Kids, health / war flags) that
the agent may never change on its own. Syncing it into the database therefore requires a *human* actor, and every
change is written to the audit log with its old and new value.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.config import ChannelConfig
from ytagent.db.models import Channel
from ytagent.guardrails import (
    HARD_CEILING_LONG_PER_DAY,
    HARD_CEILING_SHORTS_PER_DAY,
    ProtectedSettingError,
    assert_actor_may_modify,
)

log = logging.getLogger(__name__)

__all__ = ["ChannelSyncResult", "FIELD_MAP", "get_channel", "sync_channels"]

#: Channel column -> (ChannelConfig attribute path, protected-setting name or None)
FIELD_MAP: dict[str, tuple[str, str | None]] = {
    "name": ("name", None),
    "niche": ("niche", None),
    "timezone": ("timezone", None),
    "youtube_channel_id": ("youtube_channel_id", None),
    "facebook_page_id": ("facebook_page_id", None),
    "made_for_kids": ("made_for_kids", "made_for_kids"),
    "health_niche": ("health_niche", "health_niche"),
    "war_niche": ("war_niche", "war_niche"),
    "cap_long_per_day": ("caps.long_per_day", "caps.long_per_day"),
    "cap_shorts_per_day": ("caps.shorts_per_day", "caps.shorts_per_day"),
}


@dataclass
class ChannelSyncResult:
    created: list[str] = field(default_factory=list)
    updated: dict[str, dict[str, list[Any]]] = field(default_factory=dict)  # key -> {column: [old, new]}
    unchanged: list[str] = field(default_factory=list)
    not_in_config: list[str] = field(default_factory=list)  # DB rows with no channels.yaml entry (kept)
    warnings: list[str] = field(default_factory=list)


def _cfg_value(cfg: ChannelConfig, path: str) -> Any:
    obj: Any = cfg
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def get_channel(session: Session, key: str) -> Channel:
    """Return the ``Channel`` row for ``key`` or raise ``KeyError`` with a hint to run ``channels sync``."""
    ch = session.scalars(select(Channel).where(Channel.key == key)).first()
    if ch is None:
        raise KeyError(f"channel {key!r} is not in the database; run `ytagent channels sync` first")
    return ch


def sync_channels(session: Session, configs: Iterable[ChannelConfig], actor: str) -> ChannelSyncResult:
    """Create or update a ``Channel`` row per channels.yaml entry. Rows missing from the file are kept.

    Args:
        session: open session (flushed, not committed).
        configs: validated entries from :func:`ytagent.config.load_channels`.
        actor: must be a human (``audit.human(...)``) because caps and kids / niche flags are protected settings.

    Raises:
        ProtectedSettingError: ``actor`` is not a human.
    """
    if not audit.is_human(actor):
        raise ProtectedSettingError(
            f"{actor!r} may not sync channels.yaml: it carries protected settings (caps, Made for Kids, niche flags)"
        )
    result = ChannelSyncResult()
    seen: set[str] = set()
    for cfg in configs:
        seen.add(cfg.key)
        ch = session.scalars(select(Channel).where(Channel.key == cfg.key)).first()
        if cfg.caps.long_per_day > HARD_CEILING_LONG_PER_DAY or cfg.caps.shorts_per_day > HARD_CEILING_SHORTS_PER_DAY:
            result.warnings.append(
                f"{cfg.key}: caps above the code ceiling ({HARD_CEILING_LONG_PER_DAY} long / "
                f"{HARD_CEILING_SHORTS_PER_DAY} Shorts per day) are clamped when publishing"
            )
        if ch is None:
            ch = Channel(key=cfg.key)
            for column, (path, protected) in FIELD_MAP.items():
                if protected:
                    assert_actor_may_modify(actor, protected)
                setattr(ch, column, _cfg_value(cfg, path))
            session.add(ch)
            session.flush()
            audit.record(session, actor, "channel.created", "channel", ch.id, key=cfg.key,
                         values={c: getattr(ch, c) for c in FIELD_MAP})
            result.created.append(cfg.key)
            continue

        changes: dict[str, list[Any]] = {}
        for column, (path, protected) in FIELD_MAP.items():
            new = _cfg_value(cfg, path)
            old = getattr(ch, column)
            if old == new:
                continue
            if protected:
                assert_actor_may_modify(actor, protected)
            setattr(ch, column, new)
            changes[column] = [old, new]
        if changes:
            session.flush()
            audit.record(session, actor, "channel.updated", "channel", ch.id, key=cfg.key, changes=changes)
            result.updated[cfg.key] = changes
        else:
            result.unchanged.append(cfg.key)

    for key in session.scalars(select(Channel.key)).all():
        if key not in seen:
            result.not_in_config.append(key)
            result.warnings.append(f"{key}: in the database but not in channels.yaml (left unchanged)")
    session.flush()
    log.info("channels sync: %d created, %d updated, %d unchanged", len(result.created), len(result.updated),
             len(result.unchanged))
    return result
