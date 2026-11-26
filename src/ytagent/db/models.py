"""Shared database schema. Every module reads and writes through these tables.

SQLite to start, PostgreSQL by changing ``YTAGENT_DATABASE_URL``. Timestamps are stored as naive UTC.
"""

from __future__ import annotations

import enum
from datetime import UTC, date, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship

__all__ = [
    "Base",
    "utcnow",
    "Platform",
    "VideoFormat",
    "VideoStatus",
    "TopicStatus",
    "TopicOrigin",
    "RiskLevel",
    "CitationKind",
    "PermissionType",
    "DecisionType",
    "PublishStatus",
    "CostCategory",
    "ProductionStatus",
    "Channel",
    "Topic",
    "Video",
    "SourceCitation",
    "PermissionRecord",
    "ApprovalDecision",
    "PublishJob",
    "DailyMetric",
    "ChannelDailyMetric",
    "CostEntry",
    "QuotaUsage",
    "Experiment",
    "PlaybookVersion",
    "PolicySnapshot",
    "ProductionItem",
    "AuditLog",
]


def utcnow() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    type_annotation_map = {dict: JSON, list: JSON}


# ---------------------------------------------------------------- enums
class Platform(enum.StrEnum):
    YOUTUBE = "youtube"
    FACEBOOK = "facebook"


class VideoFormat(enum.StrEnum):
    LONG = "long"  # 8-20 min explainer (mid-roll eligible at 8+ min)
    SHORT = "short"  # YouTube Short / Facebook Reel, vertical, <= 3 min


class VideoStatus(enum.StrEnum):
    DRAFT = "draft"
    READY_FOR_REVIEW = "ready_for_review"
    CHANGES_REQUESTED = "changes_requested"
    REJECTED = "rejected"
    APPROVED = "approved"
    UPLOADING = "uploading"
    UPLOADED_PRIVATE = "uploaded_private"  # waiting for YouTube's copyright check to be confirmed
    MANUAL_EXPORTED = "manual_exported"  # manual-upload fallback while the API audit is pending
    SCHEDULED = "scheduled"
    PUBLISHED = "published"
    FAILED = "failed"
    IMPORTED = "imported"  # existing channel video discovered by analytics sync, not made by the agent


class TopicStatus(enum.StrEnum):
    BACKLOG = "backlog"
    SELECTED = "selected"
    REJECTED = "rejected"
    PRODUCED = "produced"


class TopicOrigin(enum.StrEnum):
    TREND = "trend"
    OUTLIER = "outlier"
    URL = "url"  # paste-a-URL analysis
    MANUAL = "manual"


class RiskLevel(enum.StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class CitationKind(enum.StrEnum):
    HEALTH_AUTHORITY = "health_authority"  # WHO, NIH, CDC, NHS ...
    PEER_REVIEWED = "peer_reviewed"
    NEWS = "news"  # named, independent news outlet
    PRIMARY = "primary"  # official docs, papers, agency data (NASA, ESA ...)
    OTHER = "other"


class PermissionType(enum.StrEnum):
    OWN = "own"
    WRITTEN = "written"
    CLIPPING_PROGRAM = "clipping_program"
    CC_BY = "cc_by"
    PUBLIC_DOMAIN = "public_domain"
    LICENSED = "licensed"  # stock library licence (Pexels, Pixabay, YouTube Audio Library ...)


class DecisionType(enum.StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    CHANGES_REQUESTED = "changes_requested"


class PublishStatus(enum.StrEnum):
    PENDING = "pending"
    UPLOADED = "uploaded"
    SCHEDULED = "scheduled"
    PUBLISHED = "published"
    FAILED = "failed"
    MANUAL = "manual"


class CostCategory(enum.StrEnum):
    LLM = "llm"
    API = "api"
    GPU = "gpu"
    VOICE = "voice"
    TOOL = "tool"
    SERVER = "server"
    STOCK = "stock"
    OTHER = "other"


class ProductionStatus(enum.StrEnum):
    """Module 8 render lifecycle. Only READY items get a Video that can enter the approval queue."""

    PLANNED = "planned"
    RENDERING = "rendering"
    QA_FAILED = "qa_failed"  # automatic QA rejected the render (glitch, flashing, silence, loudness ...)
    DUPLICATE = "duplicate"  # too close to a recent video on the channel
    READY = "ready"  # rendered, passed QA, Video created
    FAILED = "failed"  # crashed while rendering


def _enum(e: type[enum.Enum]) -> Enum:
    return Enum(e, native_enum=False, length=32, values_callable=lambda x: [m.value for m in x])


# ---------------------------------------------------------------- tables
class Channel(Base):
    """Mirror of a channels.yaml entry. Protected fields are synced from the file, never written by the agent."""

    __tablename__ = "channels"

    id: Mapped[int] = mapped_column(primary_key=True)
    key: Mapped[str] = mapped_column(String(64), unique=True)
    name: Mapped[str] = mapped_column(String(200))
    niche: Mapped[str] = mapped_column(String(100))
    timezone: Mapped[str] = mapped_column(String(64), default="UTC")
    youtube_channel_id: Mapped[str | None] = mapped_column(String(64))
    facebook_page_id: Mapped[str | None] = mapped_column(String(64))
    made_for_kids: Mapped[bool] = mapped_column(Boolean, default=False)
    health_niche: Mapped[bool] = mapped_column(Boolean, default=False)
    war_niche: Mapped[bool] = mapped_column(Boolean, default=False)
    cap_long_per_day: Mapped[int] = mapped_column(Integer, default=1)
    cap_shorts_per_day: Mapped[int] = mapped_column(Integer, default=2)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    videos: Mapped[list[Video]] = relationship(back_populates="channel")
    topics: Mapped[list[Topic]] = relationship(back_populates="channel")


class Topic(Base):
    """A scored topic in a channel's weekly backlog."""

    __tablename__ = "topics"

    id: Mapped[int] = mapped_column(primary_key=True)
    channel_id: Mapped[int] = mapped_column(ForeignKey("channels.id"))
    title: Mapped[str] = mapped_column(String(300))
    angle: Mapped[str] = mapped_column(Text, default="")
    hook: Mapped[str] = mapped_column(Text, default="")
    title_options: Mapped[list] = mapped_column(JSON, default=list)
    category: Mapped[str] = mapped_column(String(100), default="")
    origin: Mapped[TopicOrigin] = mapped_column(_enum(TopicOrigin), default=TopicOrigin.TREND)
    origin_ref: Mapped[str | None] = mapped_column(String(500))  # URL or source id
    signals: Mapped[dict] = mapped_column(JSON, default=dict)  # raw evidence used for scoring
    demand: Mapped[float] = mapped_column(Float, default=0.0)  # 0..1
    competition: Mapped[float] = mapped_column(Float, default=0.0)  # 0..1, higher = more crowded
    ad_value: Mapped[float] = mapped_column(Float, default=0.0)  # 0..1
    evergreen: Mapped[float] = mapped_column(Float, default=0.0)  # 0..1
    fit: Mapped[float] = mapped_column(Float, default=0.0)  # 0..1
    risk_level: Mapped[RiskLevel] = mapped_column(_enum(RiskLevel), default=RiskLevel.LOW)
    risk_notes: Mapped[str] = mapped_column(Text, default="")  # shown, never hidden
    score: Mapped[float] = mapped_column(Float, default=0.0)
    brief: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[TopicStatus] = mapped_column(_enum(TopicStatus), default=TopicStatus.BACKLOG)
    iso_week: Mapped[str] = mapped_column(String(10), default="")  # e.g. 2026-W48
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    channel: Mapped[Channel] = relationship(back_populates="topics")


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[int] = mapped_column(primary_key=True)
    channel_id: Mapped[int] = mapped_column(ForeignKey("channels.id"))
    topic_id: Mapped[int | None] = mapped_column(ForeignKey("topics.id"))
    parent_video_id: Mapped[int | None] = mapped_column(ForeignKey("videos.id"))  # Short -> its long video
    format: Mapped[VideoFormat] = mapped_column(_enum(VideoFormat), default=VideoFormat.LONG)
    status: Mapped[VideoStatus] = mapped_column(_enum(VideoStatus), default=VideoStatus.DRAFT)

    title: Mapped[str] = mapped_column(String(200), default="")
    title_options: Mapped[list] = mapped_column(JSON, default=list)
    description: Mapped[str] = mapped_column(Text, default="")
    tags: Mapped[list] = mapped_column(JSON, default=list)
    language: Mapped[str] = mapped_column(String(16), default="en")
    category_id: Mapped[str] = mapped_column(String(8), default="28")
    playlist_id: Mapped[str | None] = mapped_column(String(64))
    duration_s: Mapped[float | None] = mapped_column(Float)

    file_path: Mapped[str | None] = mapped_column(String(1000))
    caption_path: Mapped[str | None] = mapped_column(String(1000))  # SRT
    thumbnail_paths: Mapped[list] = mapped_column(JSON, default=list)
    chosen_thumbnail: Mapped[str | None] = mapped_column(String(1000))

    # Compliance flags. None = not yet decided -> blocks publishing (must be an explicit decision).
    made_for_kids: Mapped[bool | None] = mapped_column(Boolean)
    contains_synthetic_media: Mapped[bool | None] = mapped_column(Boolean)  # realistic AI visuals/voice
    uses_third_party_media: Mapped[bool] = mapped_column(Boolean, default=False)  # needs PermissionRecord
    is_health: Mapped[bool] = mapped_column(Boolean, default=False)
    is_war: Mapped[bool] = mapped_column(Boolean, default=False)
    reviewer_signoff_by: Mapped[str | None] = mapped_column(String(200))  # health reviewer
    reviewer_signoff_at: Mapped[datetime | None] = mapped_column(DateTime)
    copyright_check_passed: Mapped[bool | None] = mapped_column(Boolean)  # YouTube Studio "Checks"
    copyright_checked_by: Mapped[str | None] = mapped_column(String(200))
    copyright_checked_at: Mapped[datetime | None] = mapped_column(DateTime)

    scheduled_publish_at: Mapped[datetime | None] = mapped_column(DateTime)  # UTC
    published_at: Mapped[datetime | None] = mapped_column(DateTime)
    youtube_video_id: Mapped[str | None] = mapped_column(String(32), unique=True)
    facebook_video_id: Mapped[str | None] = mapped_column(String(64), unique=True)

    notes: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    channel: Mapped[Channel] = relationship(back_populates="videos")
    topic: Mapped[Topic | None] = relationship()
    citations: Mapped[list[SourceCitation]] = relationship(back_populates="video", cascade="all, delete-orphan")
    permissions: Mapped[list[PermissionRecord]] = relationship(back_populates="video")
    decisions: Mapped[list[ApprovalDecision]] = relationship(
        back_populates="video", order_by="ApprovalDecision.decided_at", cascade="all, delete-orphan"
    )
    publish_jobs: Mapped[list[PublishJob]] = relationship(back_populates="video", cascade="all, delete-orphan")
    production: Mapped[ProductionItem | None] = relationship(
        back_populates="video", uselist=False, foreign_keys="ProductionItem.video_id"
    )


class SourceCitation(Base):
    __tablename__ = "source_citations"

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"))
    url: Mapped[str] = mapped_column(String(2000))
    title: Mapped[str] = mapped_column(String(500), default="")
    publisher: Mapped[str] = mapped_column(String(200), default="")
    kind: Mapped[CitationKind] = mapped_column(_enum(CitationKind), default=CitationKind.OTHER)
    accessed_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    video: Mapped[Video] = relationship(back_populates="citations")


class PermissionRecord(Base):
    """Proof of the right to use third-party footage/music. Shown if a claim arrives."""

    __tablename__ = "permission_records"

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int | None] = mapped_column(ForeignKey("videos.id"))
    source_url: Mapped[str] = mapped_column(String(2000))
    source_owner: Mapped[str] = mapped_column(String(300), default="")
    permission_type: Mapped[PermissionType] = mapped_column(_enum(PermissionType))
    evidence: Mapped[str] = mapped_column(Text, default="")  # email text, file path, programme URL
    license_url: Mapped[str | None] = mapped_column(String(2000))
    attribution_text: Mapped[str | None] = mapped_column(Text)  # required for CC BY
    granted_at: Mapped[datetime | None] = mapped_column(DateTime)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    video: Mapped[Video | None] = relationship(back_populates="permissions")


class ApprovalDecision(Base):
    __tablename__ = "approval_decisions"

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"))
    decision: Mapped[DecisionType] = mapped_column(_enum(DecisionType))
    chosen_title: Mapped[str | None] = mapped_column(String(200))
    chosen_thumbnail: Mapped[str | None] = mapped_column(String(1000))
    comment: Mapped[str] = mapped_column(Text, default="")
    decided_by: Mapped[str] = mapped_column(String(200))  # actor string, must be "human:<name>"
    decided_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    video: Mapped[Video] = relationship(back_populates="decisions")


class PublishJob(Base):
    __tablename__ = "publish_jobs"

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"))
    platform: Mapped[Platform] = mapped_column(_enum(Platform))
    status: Mapped[PublishStatus] = mapped_column(_enum(PublishStatus), default=PublishStatus.PENDING)
    platform_video_id: Mapped[str | None] = mapped_column(String(64))
    scheduled_for: Mapped[datetime | None] = mapped_column(DateTime)  # UTC
    manual: Mapped[bool] = mapped_column(Boolean, default=False)
    attempts: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    video: Mapped[Video] = relationship(back_populates="publish_jobs")

    __table_args__ = (UniqueConstraint("video_id", "platform", name="uq_publish_video_platform"),)


class DailyMetric(Base):
    """One row per video per platform per day."""

    __tablename__ = "daily_metrics"

    id: Mapped[int] = mapped_column(primary_key=True)
    video_id: Mapped[int] = mapped_column(ForeignKey("videos.id"))
    platform: Mapped[Platform] = mapped_column(_enum(Platform))
    day: Mapped[date] = mapped_column(Date)
    impressions: Mapped[int | None] = mapped_column(Integer)
    ctr: Mapped[float | None] = mapped_column(Float)  # 0..1
    views: Mapped[int | None] = mapped_column(Integer)
    watch_time_minutes: Mapped[float | None] = mapped_column(Float)
    avg_view_duration_s: Mapped[float | None] = mapped_column(Float)
    avg_view_pct: Mapped[float | None] = mapped_column(Float)  # 0..100
    retention_30s: Mapped[float | None] = mapped_column(Float)  # share of viewers still watching at 30 s, 0..1
    shorts_viewed: Mapped[int | None] = mapped_column(Integer)
    shorts_swiped_away: Mapped[int | None] = mapped_column(Integer)
    subscribers_gained: Mapped[int | None] = mapped_column(Integer)
    subscribers_lost: Mapped[int | None] = mapped_column(Integer)
    likes: Mapped[int | None] = mapped_column(Integer)
    comments: Mapped[int | None] = mapped_column(Integer)
    shares: Mapped[int | None] = mapped_column(Integer)
    estimated_revenue: Mapped[float | None] = mapped_column(Float)  # USD
    rpm: Mapped[float | None] = mapped_column(Float)  # revenue per 1000 views, USD
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    __table_args__ = (UniqueConstraint("video_id", "platform", "day", name="uq_metric_video_platform_day"),)


class ChannelDailyMetric(Base):
    __tablename__ = "channel_daily_metrics"

    id: Mapped[int] = mapped_column(primary_key=True)
    channel_id: Mapped[int] = mapped_column(ForeignKey("channels.id"))
    platform: Mapped[Platform] = mapped_column(_enum(Platform))
    day: Mapped[date] = mapped_column(Date)
    views: Mapped[int | None] = mapped_column(Integer)
    watch_time_minutes: Mapped[float | None] = mapped_column(Float)
    subscribers_gained: Mapped[int | None] = mapped_column(Integer)
    subscribers_lost: Mapped[int | None] = mapped_column(Integer)
    estimated_revenue: Mapped[float | None] = mapped_column(Float)
    rpm: Mapped[float | None] = mapped_column(Float)
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    __table_args__ = (UniqueConstraint("channel_id", "platform", "day", name="uq_chmetric_channel_platform_day"),)


class CostEntry(Base):
    """Tool, API and GPU spend. Net revenue = platform payouts - sum(cost entries)."""

    __tablename__ = "cost_entries"

    id: Mapped[int] = mapped_column(primary_key=True)
    day: Mapped[date] = mapped_column(Date)
    channel_id: Mapped[int | None] = mapped_column(ForeignKey("channels.id"))
    category: Mapped[CostCategory] = mapped_column(_enum(CostCategory))
    amount_usd: Mapped[float] = mapped_column(Float)
    description: Mapped[str] = mapped_column(String(500), default="")
    ref: Mapped[str | None] = mapped_column(String(200))  # e.g. Claude request id
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class QuotaUsage(Base):
    """YouTube Data API units spent, keyed by the Pacific-time day the quota resets on."""

    __tablename__ = "quota_usage"

    id: Mapped[int] = mapped_column(primary_key=True)
    day_pt: Mapped[date] = mapped_column(Date)
    api: Mapped[str] = mapped_column(String(32), default="youtube_data_v3")
    operation: Mapped[str] = mapped_column(String(64))
    units: Mapped[int] = mapped_column(Integer)
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Experiment(Base):
    """Module 7: one change at a time, logged with a hypothesis and a result."""

    __tablename__ = "experiments"

    id: Mapped[int] = mapped_column(primary_key=True)
    channel_id: Mapped[int] = mapped_column(ForeignKey("channels.id"))
    variable: Mapped[str] = mapped_column(String(64))  # hook_style, length, thumbnail_style, upload_time, category
    hypothesis: Mapped[str] = mapped_column(Text)
    control: Mapped[str] = mapped_column(Text, default="")
    variant: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[str] = mapped_column(String(16), default="running")  # running|concluded|abandoned
    result: Mapped[str] = mapped_column(Text, default="")
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime)


class PlaybookVersion(Base):
    """Module 7: versioned per-channel 'what works' file that prompts read from."""

    __tablename__ = "playbook_versions"

    id: Mapped[int] = mapped_column(primary_key=True)
    channel_id: Mapped[int] = mapped_column(ForeignKey("channels.id"))
    version: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    rationale: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)

    __table_args__ = (UniqueConstraint("channel_id", "version", name="uq_playbook_channel_version"),)


class PolicySnapshot(Base):
    """Monthly snapshot of a YouTube / Meta policy page, to flag changes in the monthly review."""

    __tablename__ = "policy_snapshots"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    url: Mapped[str] = mapped_column(String(2000))
    content_hash: Mapped[str] = mapped_column(String(64))
    changed: Mapped[bool] = mapped_column(Boolean, default=False)
    snapshot_path: Mapped[str | None] = mapped_column(String(1000))
    fetched_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class ProductionItem(Base):
    """Module 8: one code-rendered scene (a Short) or a weekly compilation, from plan to finished file.

    ``scene_spec`` is the full :class:`ytagent.production.spec.SceneSpec` (template, seed, params, palette, audio,
    hook). Rendering is deterministic, so the same spec re-renders the same scene, e.g. at 16:9 for the weekly
    compilation. ``qa_passed`` must be True before the linked Video can be published (see guardrails).
    """

    __tablename__ = "production_items"

    id: Mapped[int] = mapped_column(primary_key=True)
    channel_id: Mapped[int] = mapped_column(ForeignKey("channels.id"), index=True)
    video_id: Mapped[int | None] = mapped_column(ForeignKey("videos.id"), unique=True)
    format: Mapped[VideoFormat] = mapped_column(_enum(VideoFormat), default=VideoFormat.SHORT)
    status: Mapped[ProductionStatus] = mapped_column(_enum(ProductionStatus), default=ProductionStatus.PLANNED)

    template: Mapped[str] = mapped_column(String(64))  # template key, or "compilation"
    series: Mapped[str] = mapped_column(String(120), default="")
    episode: Mapped[int | None] = mapped_column(Integer)
    plan_date: Mapped[date] = mapped_column(Date, index=True)  # channel-local day it is produced for
    slot_index: Mapped[int | None] = mapped_column(Integer)  # which of the day's slots it is meant for
    scene_spec: Mapped[dict] = mapped_column(JSON, default=dict)
    fingerprint: Mapped[str] = mapped_column(String(64), index=True, default="")  # viewer-noticeable variation
    plan_notes: Mapped[dict] = mapped_column(JSON, default=dict)  # planner rationale, LLM hints, bandit weights
    compiled_from: Mapped[list] = mapped_column(JSON, default=list)  # ProductionItem ids (compilations only)

    video_path: Mapped[str | None] = mapped_column(String(1000))  # final muxed MP4
    audio_path: Mapped[str | None] = mapped_column(String(1000))
    outcome: Mapped[dict] = mapped_column(JSON, default=dict)  # what happened on screen (winner colour, count ...)
    stats: Mapped[dict] = mapped_column(JSON, default=dict)  # render stats (frames, objects, glitches, timings)
    chapters: Mapped[list] = mapped_column(JSON, default=list)  # [[t_seconds, label], ...]
    keyframe_hashes: Mapped[list] = mapped_column(JSON, default=list)  # perceptual hashes for near-duplicate checks
    qa: Mapped[dict] = mapped_column(JSON, default=dict)  # QAReport as dict: findings + measurements
    qa_passed: Mapped[bool | None] = mapped_column(Boolean)
    render_seconds: Mapped[float | None] = mapped_column(Float)
    error: Mapped[str] = mapped_column(Text, default="")

    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, onupdate=utcnow)

    channel: Mapped[Channel] = relationship()
    video: Mapped[Video | None] = relationship(back_populates="production", foreign_keys=[video_id])

    __table_args__ = (Index("ix_production_channel_template", "channel_id", "template"),)


class AuditLog(Base):
    __tablename__ = "audit_log"

    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    actor: Mapped[str] = mapped_column(String(200))  # "human:<name>" | "agent:<module>" | "system"
    action: Mapped[str] = mapped_column(String(100))
    entity: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[str | None] = mapped_column(String(64))
    details: Mapped[dict] = mapped_column(JSON, default=dict)

    # list_policy_events / opening-balance lookups filter on these; the log only grows.
    __table_args__ = (Index("ix_audit_action_entity", "action", "entity", "entity_id"),)
