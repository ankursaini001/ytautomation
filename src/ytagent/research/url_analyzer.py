"""Paste-a-URL analysis.

Given a YouTube URL, read the video's public metadata, view velocity and top comments, explain why it performs
and draft a brief for an ORIGINAL video on the same topic with a different angle.

Clipping eligibility: only our own videos (channel id matches a configured channel) or videos with a recorded
``PermissionRecord`` may go to the clipping pipeline. Everything else is analysed only: never downloaded, clipped
or re-uploaded.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any
from urllib.parse import parse_qs, urlsplit

from pydantic import BaseModel, Field, field_validator
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.config import ChannelConfig
from ytagent.db.models import Channel, PermissionRecord, RiskLevel, Topic, TopicOrigin, TopicStatus
from ytagent.llm import LLM
from ytagent.platforms.base import PublicVideo, PublicVideoSource
from ytagent.research.backlog import iso_week_label
from ytagent.research.prompts import latest_playbook, url_analysis_system_prompt, url_analysis_user_prompt
from ytagent.research.scoring import (
    UNKNOWN_COMPETITION,
    TopicWeights,
    ad_value_note,
    assess_risk,
    demand_from_signals,
    max_level,
    score_topic,
)
from ytagent.research.signals import SRC_YT_OUTLIER, TrendSignal
from ytagent.research.sources import to_naive_utc
from ytagent.research.sources.youtube_trends import (
    SUBSCRIBER_FLOOR,
    outlier_ratio,
    video_age_days,
    video_url,
    views_per_day,
)

log = logging.getLogger(__name__)

ACTOR = audit.agent("research")
LLM_PURPOSE = "research.url_analysis"

_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {
    "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
    "youtube-nocookie.com", "www.youtube-nocookie.com",
}
_SHORT_HOSTS = {"youtu.be", "www.youtu.be"}
_PATH_PREFIXES = ("shorts", "live", "embed", "v", "e")

ANALYSE_ONLY_NOTE = ("Not our video and no permission on record: analyse only. Do not download, clip or "
                     "re-upload it; make an original video instead.")


class InvalidYouTubeURL(ValueError):
    """The input is not a recognisable YouTube video URL."""


class VideoNotFound(LookupError):
    """The video id does not resolve to a public video."""


# ---------------------------------------------------------------- URL parsing
def parse_youtube_url(url: str) -> str:
    """Extract the 11-character video id from any common YouTube URL form.

    Accepts ``watch?v=``, ``youtu.be/<id>``, ``/shorts/<id>``, ``/live/<id>``, ``/embed/<id>``, ``/v/<id>``, the
    ``m.``/``music.`` hosts and ``youtube-nocookie.com``, with or without scheme. Raises ``InvalidYouTubeURL``
    for anything else (including look-alike hosts such as ``youtube.com.evil.example``).
    """
    raw = (url or "").strip()
    if not raw:
        raise InvalidYouTubeURL("empty URL")
    if "://" not in raw:
        raw = "https://" + raw
    try:
        parts = urlsplit(raw)
    except ValueError as e:
        raise InvalidYouTubeURL(f"unparseable URL: {url!r}") from e
    if parts.scheme.lower() not in ("http", "https"):
        raise InvalidYouTubeURL(f"unsupported scheme in {url!r}")
    host = (parts.hostname or "").lower().rstrip(".")
    segments = [s for s in parts.path.split("/") if s]

    vid: str | None = None
    if host in _SHORT_HOSTS:
        vid = segments[0] if segments else None
    elif host in _YOUTUBE_HOSTS:
        if segments and segments[0] == "watch":
            vid = (parse_qs(parts.query).get("v") or [None])[0]
        elif len(segments) >= 2 and segments[0] in _PATH_PREFIXES:
            vid = segments[1]
        elif not segments:
            vid = (parse_qs(parts.query).get("v") or [None])[0]
    else:
        raise InvalidYouTubeURL(f"not a YouTube URL: {url!r}")

    if not vid or not _VIDEO_ID_RE.match(vid):
        raise InvalidYouTubeURL(f"no valid video id in {url!r}")
    return vid


def try_parse_youtube_url(url: str) -> str | None:
    """``parse_youtube_url`` that returns ``None`` instead of raising."""
    try:
        return parse_youtube_url(url)
    except InvalidYouTubeURL:
        return None


# ---------------------------------------------------------------- LLM schema
class PerformanceExplanation(BaseModel):
    packaging: str = Field(description="What the title/thumbnail promise does for clicks")
    hook: str = Field(description="How the opening earns attention")
    timing: str = Field(description="News cycle, seasonality, publish timing")
    audience: str = Field(description="Who watches and why")
    summary: str = Field(description="One-paragraph explanation")


class OriginalVideoBrief(BaseModel):
    working_title: str
    angle: str
    differentiation: str = Field(description="How this differs from the analysed video")
    title_options: list[str] = Field(min_length=1, description="3-5 honest titles")
    hook: str
    outline: list[str] = Field(description="5-10 beats")
    claims_to_verify: list[str]
    suggested_sources: list[str]

    @field_validator("title_options")
    @classmethod
    def _clean_titles(cls, v: list[str]) -> list[str]:
        out = []
        for t in v:
            t = (t or "").strip().replace("<", "").replace(">", "")[:100]
            if t and t not in out:
                out.append(t)
        if not out:
            raise ValueError("at least one title option required")
        return out[:5]


class UrlInsight(BaseModel):
    comment_themes: list[str]
    why_it_performs: PerformanceExplanation
    brief: OriginalVideoBrief
    risk_notes: str


# ---------------------------------------------------------------- result
@dataclass
class UrlAnalysis:
    url: str
    video_id: str
    video: PublicVideo
    subscribers: int | None
    age_days: float | None
    views_per_day: float | None
    outlier_ratio: float | None
    comments_sampled: int
    insight: UrlInsight
    clipping_eligible: bool
    clipping_reason: str
    risk_level: RiskLevel
    risk_notes: str
    analyzed_at: datetime
    own_channel_key: str | None = None
    permission_record_id: int | None = None
    warnings: list[str] = field(default_factory=list)
    risk_items: list[str] = field(default_factory=list)  # individual notes behind ``risk_notes``

    @property
    def canonical_url(self) -> str:
        return video_url(self.video_id)

    def metrics(self) -> dict[str, Any]:
        """Public statistics and derived metrics as a JSON-safe dict."""
        v = self.video
        return {
            "video_id": self.video_id,
            "channel_id": v.channel_id,
            "channel_title": v.channel_title,
            "published_at": v.published_at.isoformat() if v.published_at else None,
            "views": v.view_count,
            "likes": v.like_count,
            "comments": v.comment_count,
            "duration_s": v.duration_s,
            "subscribers": self.subscribers,
            "age_days": round(self.age_days, 2) if self.age_days is not None else None,
            "views_per_day": round(self.views_per_day, 1) if self.views_per_day is not None else None,
            "outlier_ratio": round(self.outlier_ratio, 3) if self.outlier_ratio is not None else None,
        }

    def to_dict(self) -> dict[str, Any]:
        """Full JSON-safe representation for the dashboard / CLI."""
        return {
            "url": self.url,
            "canonical_url": self.canonical_url,
            "title": self.video.title,
            "metrics": self.metrics(),
            "comments_sampled": self.comments_sampled,
            "insight": self.insight.model_dump(),
            "clipping_eligible": self.clipping_eligible,
            "clipping_reason": self.clipping_reason,
            "own_channel_key": self.own_channel_key,
            "permission_record_id": self.permission_record_id,
            "risk_level": self.risk_level.value,
            "risk_notes": self.risk_notes,
            "analyzed_at": self.analyzed_at.isoformat(),
            "warnings": list(self.warnings),
        }

    def brief_markdown(self) -> str:
        """The original-video brief plus the performance explanation, as Markdown (stored in ``Topic.brief``)."""
        b, w = self.insight.brief, self.insight.why_it_performs

        def bullets(items: list[str]) -> str:
            return "\n".join(f"- {i}" for i in items) or "- (none)"

        m = self.metrics()
        outline = "\n".join(f"{i}. {beat}" for i, beat in enumerate(b.outline, 1)) or "1. (none)"
        return f"""# {b.working_title}

**Angle:** {b.angle}

**How it differs from the source video:** {b.differentiation}

**Hook (first 5 s):** {b.hook}

## Title options
{bullets(b.title_options)}

## Outline
{outline}

## Claims to verify before scripting
{bullets(b.claims_to_verify)}

## Suggested sources
{bullets(b.suggested_sources)}

## Why the source video performs
- Packaging: {w.packaging}
- Hook: {w.hook}
- Timing: {w.timing}
- Audience: {w.audience}

{w.summary}

## Source video (analysed, not downloaded)
- {self.canonical_url} "{self.video.title}" by {self.video.channel_title or self.video.channel_id}
- Views: {m["views"]}, views/day: {m["views_per_day"]}, subscribers: {m["subscribers"]}, outlier ratio: {m["outlier_ratio"]}
- Comment themes: {"; ".join(self.insight.comment_themes) or "(none)"}
- Clipping: {"eligible" if self.clipping_eligible else "NOT eligible"} ({self.clipping_reason})
- Risk: {self.risk_level.value}{(" - " + self.risk_notes) if self.risk_notes else ""}
"""


# ---------------------------------------------------------------- clipping eligibility
def _now_naive(now: datetime | None) -> datetime:
    if now is None:
        return datetime.now(UTC).replace(tzinfo=None)
    if now.tzinfo is not None:
        return now.astimezone(UTC).replace(tzinfo=None)
    return now


def find_permission(session: Session, video_id: str, url: str | None = None,
                    now: datetime | None = None) -> PermissionRecord | None:
    """A non-expired ``PermissionRecord`` whose ``source_url`` points at ``video_id`` (any YouTube URL form)."""
    now = _now_naive(now)
    conds = [PermissionRecord.source_url.contains(video_id)]
    if url:
        conds.append(PermissionRecord.source_url == url.strip())
    rows = session.scalars(select(PermissionRecord).where(or_(*conds)).order_by(PermissionRecord.id.desc()))
    for rec in rows:
        if rec.expires_at is not None and rec.expires_at <= now:
            continue
        if rec.source_url.strip() == (url or "").strip() or try_parse_youtube_url(rec.source_url) == video_id:
            return rec
    return None


def own_channel_key(session: Session, youtube_channel_id: str,
                    channel_configs: list[ChannelConfig] | None = None) -> str | None:
    """Key of the configured channel (channels.yaml list or ``channels`` table) that owns ``youtube_channel_id``."""
    if not youtube_channel_id:
        return None
    for cfg in channel_configs or []:
        if cfg.youtube_channel_id and cfg.youtube_channel_id == youtube_channel_id:
            return cfg.key
    row = session.scalars(select(Channel).where(Channel.youtube_channel_id == youtube_channel_id)).first()
    return row.key if row else None


def clipping_eligibility(session: Session, video: PublicVideo, url: str,
                         channel_configs: list[ChannelConfig] | None = None,
                         now: datetime | None = None) -> tuple[bool, str, str | None, int | None]:
    """(eligible, reason, own_channel_key, permission_record_id) for sending a video to the clipping pipeline."""
    key = own_channel_key(session, video.channel_id, channel_configs)
    if key:
        return True, f"own video: uploaded by configured channel {key!r} ({video.channel_id})", key, None
    rec = find_permission(session, video.video_id, url, now)
    if rec:
        owner = f" from {rec.source_owner}" if rec.source_owner else ""
        expiry = f", expires {rec.expires_at:%Y-%m-%d}" if rec.expires_at else ""
        return (True, f"permission on record #{rec.id}: {rec.permission_type.value}{owner}{expiry}",
                None, rec.id)
    return False, ANALYSE_ONLY_NOTE, None, None


# ---------------------------------------------------------------- analysis
def analyze_url(
    session: Session,
    url: str,
    public_source: PublicVideoSource,
    llm: LLM,
    channel_cfg: ChannelConfig | None = None,
    now: datetime | None = None,
    *,
    channel_configs: list[ChannelConfig] | None = None,
    max_comments: int = 50,
) -> UrlAnalysis:
    """Analyse a YouTube video from public data and draft an original-video brief.

    Raises ``InvalidYouTubeURL`` for non-YouTube input and ``VideoNotFound`` when the id doesn't resolve.
    ``channel_configs`` (e.g. ``load_channels()``) plus the ``channels`` table decide own-video status;
    ``channel_cfg`` is also checked and sets the persona/niche of the brief.
    """
    now = _now_naive(now)
    video_id = parse_youtube_url(url)
    warnings: list[str] = []

    details = public_source.video_details([video_id])
    video = next((v for v in details if v.video_id == video_id), None)
    if video is None:
        raise VideoNotFound(f"video {video_id} not found or not public")

    subscribers = video.channel_subscriber_count
    if subscribers is None and video.channel_id:
        try:
            subscribers = public_source.channel_subscribers([video.channel_id]).get(video.channel_id)
        except Exception as e:
            warnings.append(f"subscriber count unavailable: {type(e).__name__}: {e}")
    if subscribers is None:
        warnings.append("channel hides its subscriber count; outlier ratio not computed")

    age = video_age_days(video.published_at, now)
    vpd = views_per_day(video.view_count, video.published_at, now)
    ratio = outlier_ratio(video.view_count, subscribers, SUBSCRIBER_FLOOR)

    try:
        comments = [c for c in public_source.top_comments(video_id, max_results=max_comments) if c and c.strip()]
    except Exception as e:  # comments disabled, quota, etc.
        comments = []
        warnings.append(f"comments unavailable: {type(e).__name__}: {e}")

    facts = {
        "title": video.title,
        "channel_title": video.channel_title,
        "published_at": video.published_at.isoformat() if video.published_at else None,
        "age_days": round(age, 2) if age is not None else None,
        "views": video.view_count,
        "likes": video.like_count,
        "comment_count": video.comment_count,
        "duration_s": video.duration_s,
        "is_short": bool(video.duration_s is not None and video.duration_s <= 180),
        "category_id": video.category_id,
        "tags": video.tags[:30],
        "description": (video.description or "")[:2000],
        "default_language": video.default_language,
        "channel_subscribers": subscribers,
        "views_per_day": round(vpd, 1) if vpd is not None else None,
        "outlier_ratio_views_per_subscriber": round(ratio, 3) if ratio is not None else None,
    }
    playbook = None
    if channel_cfg is not None:
        row = session.scalars(select(Channel).where(Channel.key == channel_cfg.key)).first()
        playbook = latest_playbook(session, row.id) if row else None
    insight = llm.structured(
        url_analysis_system_prompt(channel_cfg, playbook),
        url_analysis_user_prompt(facts, comments, max_comments=max_comments),
        UrlInsight,
        purpose=LLM_PURPOSE,
    )

    cfgs = list(channel_configs or [])
    if channel_cfg is not None and channel_cfg not in cfgs:
        cfgs.append(channel_cfg)
    eligible, reason, own_key, perm_id = clipping_eligibility(session, video, url, cfgs, now)

    risk_text = " ".join([video.title, insight.brief.working_title, insight.brief.angle, insight.brief.hook,
                          *insight.brief.title_options])
    risk = assess_risk(risk_text, channel_cfg)
    if insight.risk_notes.strip() and insight.risk_notes.strip().lower() not in {"none", "n/a", "no", "-"}:
        risk.add("", RiskLevel.MEDIUM, f"analysis note: {insight.risk_notes.strip()}")

    analysis = UrlAnalysis(
        url=url.strip(), video_id=video_id, video=video, subscribers=subscribers, age_days=age,
        views_per_day=vpd, outlier_ratio=ratio, comments_sampled=len(comments), insight=insight,
        clipping_eligible=eligible, clipping_reason=reason, risk_level=risk.level, risk_notes=risk.notes_text(),
        analyzed_at=now, own_channel_key=own_key, permission_record_id=perm_id, warnings=warnings,
        risk_items=list(risk.notes),
    )
    audit.record(session, ACTOR, "url.analyzed", "video_url", video_id, url=analysis.url,
                 channel=channel_cfg.key if channel_cfg else None, clipping_eligible=eligible,
                 clipping_reason=reason, views_per_day=analysis.metrics()["views_per_day"],
                 outlier_ratio=analysis.metrics()["outlier_ratio"])
    session.flush()
    return analysis


def save_as_topic(
    session: Session,
    analysis: UrlAnalysis,
    channel: Channel,
    channel_cfg: ChannelConfig | None = None,
    *,
    weights: TopicWeights | None = None,
    fit: float = 0.7,
    evergreen: float = 0.5,
) -> Topic:
    """Persist the analysis as a BACKLOG ``Topic`` (origin URL). Re-saving the same video for a channel returns
    the existing topic instead of creating a duplicate."""
    existing = session.scalars(
        select(Topic).where(Topic.channel_id == channel.id, Topic.origin == TopicOrigin.URL,
                            Topic.origin_ref == analysis.canonical_url)
    ).first()
    if existing is not None:
        return existing

    b = analysis.insight.brief
    sig = TrendSignal(
        source=SRC_YT_OUTLIER, title=analysis.video.title, url=analysis.canonical_url,
        metric=analysis.outlier_ratio, metric_name="yt_outlier_ratio",
        published_at=to_naive_utc(analysis.video.published_at),
        extra=analysis.metrics(),
    )
    demand = demand_from_signals([sig]) if analysis.outlier_ratio is not None else 0.0
    ad_value = channel_cfg.relative_ad_value if channel_cfg else 0.5

    risk = assess_risk(" ".join([b.working_title, b.angle, b.hook, *b.title_options]), channel_cfg or channel)
    for note in analysis.risk_items:
        risk.add("", RiskLevel.LOW, note)
    risk.level = max_level(risk.level, analysis.risk_level)
    low_ad = ad_value_note(ad_value)
    if low_ad:
        risk.add("low_ad_value", RiskLevel.LOW, low_ad)
    weights = weights or TopicWeights()
    score = score_topic(demand, UNKNOWN_COMPETITION, ad_value, evergreen, fit, weights, risk=risk)

    topic = Topic(
        channel_id=channel.id,
        title=b.working_title[:300],
        angle=b.angle,
        hook=b.hook,
        title_options=list(b.title_options),
        category="",
        origin=TopicOrigin.URL,
        origin_ref=analysis.canonical_url,
        signals={
            "url_analysis": analysis.to_dict(),
            "supporting": [sig.to_dict()],
            "competition": None,
            "risk_categories": sorted(risk.categories),
            "needs_qualified_reviewer": risk.needs_qualified_reviewer,
            "weights": weights.to_dict(),
            "notes": ["competition not measured", "fit/evergreen are defaults; review before selecting"],
        },
        demand=demand,
        competition=UNKNOWN_COMPETITION,
        ad_value=ad_value,
        evergreen=evergreen,
        fit=fit,
        risk_level=risk.level,
        risk_notes=risk.notes_text(),
        score=score,
        brief=analysis.brief_markdown(),
        status=TopicStatus.BACKLOG,
        iso_week=iso_week_label(analysis.analyzed_at),
    )
    session.add(topic)
    session.flush()
    audit.record(session, ACTOR, "topic.created", "topic", topic.id, channel=channel.key, origin=TopicOrigin.URL,
                 source_url=analysis.canonical_url, clipping_eligible=analysis.clipping_eligible,
                 score=topic.score, risk_level=topic.risk_level)
    session.flush()
    return topic


__all__ = [
    "ANALYSE_ONLY_NOTE",
    "InvalidYouTubeURL",
    "OriginalVideoBrief",
    "PerformanceExplanation",
    "UrlAnalysis",
    "UrlInsight",
    "VideoNotFound",
    "analyze_url",
    "clipping_eligibility",
    "find_permission",
    "own_channel_key",
    "parse_youtube_url",
    "save_as_topic",
    "try_parse_youtube_url",
]
