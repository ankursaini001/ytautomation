"""Weekly topic backlog: signals -> LLM candidate topics -> competition -> score -> ``Topic`` rows.

Idempotent within an ISO week: re-running skips topics whose normalised title is already in that week's
backlog for the channel. Low-ad-value and risky topics are kept and marked in ``risk_notes``.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.config import ChannelConfig
from ytagent.db.models import Channel, RiskLevel, Topic, TopicOrigin, TopicStatus
from ytagent.llm import LLM
from ytagent.platforms.base import PublicVideoSource
from ytagent.research.prompts import backlog_user_prompt, latest_playbook, research_system_prompt
from ytagent.research.scoring import (
    UNKNOWN_COMPETITION,
    RiskAssessment,
    TopicWeights,
    ad_value_note,
    assess_risk,
    competition_from_search,
    demand_from_signals,
    score_topic,
    signal_strength,
)
from ytagent.research.signals import SRC_YT_OUTLIER, Collector, TrendSignal

log = logging.getLogger(__name__)

ACTOR = audit.agent("research")
LLM_PURPOSE = "research.backlog"
MAX_SIGNALS_IN_PROMPT = 150
COMPETITION_WINDOW_DAYS = 14
_NON_RISK_NOTES = {"", "none", "n/a", "na", "no", "no risk", "no risks", "low", "-", "none.", "nothing"}


# ---------------------------------------------------------------- LLM schema
def _clamp01(v: Any) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return 0.0
    return min(1.0, max(0.0, f))


class CandidateTopic(BaseModel):
    """One topic proposed by the LLM from the week's signals."""

    title: str = Field(description="Short working title for the topic")
    category: str = Field(description="One of the channel's topic categories")
    angle: str = Field(description="What makes this take different and useful")
    hook: str = Field(description="Spoken line for the first five seconds")
    title_options: list[str] = Field(min_length=3, description="3-5 honest, publishable titles")
    evergreen: float = Field(description="0..1, how long the topic stays searchable")
    fit: float = Field(description="0..1, fit with the channel's niche and persona")
    risk_notes: str = Field(description="Policy / ad-suitability risks, empty if none")
    signal_indexes: list[int] = Field(description="Indexes of supporting evidence")
    search_query: str = Field(description="2-6 word YouTube search query for competition")

    @field_validator("title_options")
    @classmethod
    def _clean_titles(cls, v: list[str]) -> list[str]:
        seen: set[str] = set()
        out: list[str] = []
        for t in v:
            t = (t or "").strip().replace("<", "").replace(">", "")[:100]
            if t and t.lower() not in seen:
                seen.add(t.lower())
                out.append(t)
        if len(out) < 3:
            raise ValueError("need at least 3 distinct title options")
        return out[:5]

    @field_validator("evergreen", "fit", mode="before")
    @classmethod
    def _clamp(cls, v: Any) -> float:
        return _clamp01(v)

    @field_validator("title", "category", "angle", "hook", "risk_notes", "search_query")
    @classmethod
    def _strip(cls, v: str) -> str:
        return (v or "").strip()


class BacklogDraft(BaseModel):
    topics: list[CandidateTopic]


# ---------------------------------------------------------------- results
@dataclass
class BacklogResult:
    iso_week: str
    topics: list[Topic]  # newly created, ranked by score (highest first)
    skipped_duplicates: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    signal_count: int = 0
    source_counts: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------- helpers
def iso_week_label(dt: datetime) -> str:
    """ISO week label like ``2026-W48``."""
    y, w, _ = dt.isocalendar()
    return f"{y}-W{w:02d}"


def normalize_title(title: str) -> str:
    """Case-, accent- and punctuation-insensitive form used for duplicate detection."""
    t = unicodedata.normalize("NFKD", title or "")
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).casefold()
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _naive_utc(dt: datetime | None) -> datetime:
    if dt is None:
        return datetime.now(UTC).replace(tzinfo=None)
    if dt.tzinfo is not None:
        return dt.astimezone(UTC).replace(tzinfo=None)
    return dt


def week_topics(session: Session, channel: Channel, iso_week: str) -> list[Topic]:
    """All topics for a channel's week, ranked by score (highest first)."""
    return list(session.scalars(
        select(Topic).where(Topic.channel_id == channel.id, Topic.iso_week == iso_week)
        .order_by(Topic.score.desc(), Topic.id)
    ))


def _select_signals(signals: list[TrendSignal], limit: int) -> list[TrendSignal]:
    """Keep the strongest signals for the prompt while preserving source diversity (round-robin by source)."""
    if len(signals) <= limit:
        return list(signals)
    by_source: dict[str, list[TrendSignal]] = {}
    for s in signals:
        by_source.setdefault(s.source, []).append(s)
    for lst in by_source.values():
        lst.sort(key=signal_strength, reverse=True)
    out: list[TrendSignal] = []
    while len(out) < limit and any(by_source.values()):
        for src in list(by_source):
            if by_source[src] and len(out) < limit:
                out.append(by_source[src].pop(0))
    return out


def _measure_competition(public_source: PublicVideoSource, query: str, now: datetime) -> tuple[float, dict]:
    results = public_source.search_recent(query, published_after=now - timedelta(days=COMPETITION_WINDOW_DAYS),
                                          max_results=25)
    missing = sorted({v.channel_id for v in results if v.channel_subscriber_count is None})
    subs: dict[str, int | None] = {}
    if missing:
        subs = public_source.channel_subscribers(missing)
    comp = competition_from_search(results, subs, max_results=25)
    known = [v.channel_subscriber_count if v.channel_subscriber_count is not None else subs.get(v.channel_id)
             for v in results]
    known = sorted(k for k in known if k is not None)
    evidence = {
        "query": query,
        "recent_videos": len(results),
        "median_subscribers": known[len(known) // 2] if known else None,
        "window_days": COMPETITION_WINDOW_DAYS,
    }
    return comp, evidence


def _merge_llm_risk(risk: RiskAssessment, llm_notes: str) -> None:
    if llm_notes.strip().lower() in _NON_RISK_NOTES:
        return
    risk.add("", RiskLevel.MEDIUM, f"research note: {llm_notes.strip()}")


# ---------------------------------------------------------------- main entry
def build_weekly_backlog(
    session: Session,
    channel_cfg: ChannelConfig,
    channel: Channel,
    collector: Collector,
    public_source: PublicVideoSource | None,
    llm: LLM,
    now: datetime | None = None,
    max_topics: int = 15,
    *,
    weights: TopicWeights | None = None,
) -> BacklogResult:
    """Build (or top up) this ISO week's ranked topic backlog for one channel.

    Collects signals, asks the LLM for candidate topics, measures competition with ``public_source`` when
    available, scores each topic and persists new ``Topic`` rows (status BACKLOG). Titles already in this week's
    backlog are skipped. The session is flushed, not committed; the caller owns the transaction.
    """
    if channel.key != channel_cfg.key:
        raise ValueError(f"channel row {channel.key!r} does not match config {channel_cfg.key!r}")
    now = _naive_utc(now)
    week = iso_week_label(now)
    weights = weights or TopicWeights()

    collected = collector.collect(channel_cfg, now)
    result = BacklogResult(iso_week=week, topics=[], warnings=list(collected.warnings),
                           signal_count=len(collected.signals), source_counts=dict(collected.counts))
    if public_source is None:
        result.warnings.append("youtube: no public data source configured; competition not measured")
    if not collected.signals:
        result.warnings.append("no trend signals collected; backlog not generated")
        audit.record(session, ACTOR, "backlog.skipped", "channel", channel.id, iso_week=week,
                     reason="no signals", warnings=result.warnings)
        session.flush()
        return result

    existing = week_topics(session, channel, week)
    seen = {normalize_title(t.title) for t in existing}
    prompt_signals = _select_signals(collected.signals, MAX_SIGNALS_IN_PROMPT)

    playbook = latest_playbook(session, channel.id)
    draft = llm.structured(
        research_system_prompt(channel_cfg, playbook),
        backlog_user_prompt(channel_cfg, prompt_signals, max_topics, week, [t.title for t in existing]),
        BacklogDraft,
        purpose=LLM_PURPOSE,
    )

    scored: list[Topic] = []
    for cand in draft.topics:
        key = normalize_title(cand.title)
        if not key:
            continue
        if key in seen:
            result.skipped_duplicates.append(cand.title)
            continue
        seen.add(key)

        support = [prompt_signals[i] for i in dict.fromkeys(cand.signal_indexes) if 0 <= i < len(prompt_signals)]
        origin = TopicOrigin.OUTLIER if any(s.source == SRC_YT_OUTLIER for s in support) else TopicOrigin.TREND
        demand = demand_from_signals(support, now)

        competition, comp_evidence = UNKNOWN_COMPETITION, None
        notes_extra: list[str] = []
        if public_source is not None:
            try:
                competition, comp_evidence = _measure_competition(public_source, cand.search_query or cand.title, now)
            except Exception as e:
                result.warnings.append(f"competition for {cand.title!r}: {type(e).__name__}: {e}")
                notes_extra.append("competition not measured")
        else:
            notes_extra.append("competition not measured")

        ad_value = channel_cfg.relative_ad_value
        risk = assess_risk(" ".join([cand.title, cand.angle, cand.hook, cand.category, *cand.title_options]),
                           channel_cfg)
        _merge_llm_risk(risk, cand.risk_notes)
        low_ad = ad_value_note(ad_value)
        if low_ad:
            risk.add("low_ad_value", RiskLevel.LOW, low_ad)
        score = score_topic(demand, competition, ad_value, cand.evergreen, cand.fit, weights, risk=risk)

        category = cand.category
        if channel_cfg.topic_categories and category not in channel_cfg.topic_categories:
            match = next((c for c in channel_cfg.topic_categories if c.lower() == category.lower()), None)
            category = match or category

        topic = Topic(
            channel_id=channel.id,
            title=cand.title[:300],
            angle=cand.angle,
            hook=cand.hook,
            title_options=cand.title_options,
            category=category[:100],
            origin=origin,
            origin_ref=support[0].url if support and support[0].url else None,
            signals={
                "supporting": [s.to_dict() for s in support],
                "competition": comp_evidence,
                "search_query": cand.search_query,
                "risk_categories": sorted(risk.categories),
                "needs_qualified_reviewer": risk.needs_qualified_reviewer,
                "weights": weights.to_dict(),
                "notes": notes_extra,
            },
            demand=demand,
            competition=competition,
            ad_value=ad_value,
            evergreen=cand.evergreen,
            fit=cand.fit,
            risk_level=risk.level,
            risk_notes=risk.notes_text(),
            score=score,
            status=TopicStatus.BACKLOG,
            iso_week=week,
        )
        scored.append(topic)

    scored.sort(key=lambda t: t.score, reverse=True)
    room = max(0, max_topics - len(existing))
    kept, dropped = scored[:room], scored[room:]
    for t in kept:
        session.add(t)
    session.flush()
    for t in kept:
        audit.record(session, ACTOR, "topic.created", "topic", t.id, channel=channel.key, iso_week=week,
                     title=t.title, origin=t.origin, score=t.score, risk_level=t.risk_level)
    audit.record(session, ACTOR, "backlog.built", "channel", channel.id, iso_week=week, created=len(kept),
                 skipped_duplicates=len(result.skipped_duplicates), over_limit=len(dropped),
                 signals=result.signal_count, sources=result.source_counts, warnings=result.warnings)
    session.flush()
    result.topics = kept
    if dropped:
        result.warnings.append(f"{len(dropped)} lower-scoring candidates dropped: week already has "
                               f"{len(existing)} of max {max_topics} topics")
    return result


__all__ = [
    "BacklogDraft",
    "BacklogResult",
    "CandidateTopic",
    "build_weekly_backlog",
    "iso_week_label",
    "normalize_title",
    "week_topics",
]
