"""Build concrete clients from settings and channel configuration.

Library modules depend only on protocols (``LLM``, ``VideoPublisher``, ``MetricsSource``, ``PublicVideoSource``);
this module is the single place that turns settings + stored credentials into real objects. Every heavy import
(Anthropic SDK, googleapiclient, Graph client) happens inside the function that needs it, so the CLI starts, and
commands that need no credentials run, on a machine with nothing connected yet.

Credentials are per channel (one YouTube OAuth token per channel key, one Page token per Facebook Page), so the
:class:`~ytagent.publishing.publisher.Publisher` built here resolves its platform clients per video.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.config import Settings, get_settings
from ytagent.db.models import Channel, Platform, Video

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ytagent.llm import LLM
    from ytagent.platforms.base import MetricsSource, PublicVideoSource, VideoPublisher
    from ytagent.platforms.facebook import FacebookMetricsSource, FacebookPublisher, GraphClient
    from ytagent.platforms.youtube import (
        QuotaTracker,
        YouTubeMetricsSource,
        YouTubePublicSource,
        YouTubePublisher,
    )
    from ytagent.publishing.publisher import Publisher
    from ytagent.research.signals import Collector
    from ytagent.secrets import SecretStore

log = logging.getLogger(__name__)

__all__ = [
    "MetricsSourceSpec",
    "build_publisher",
    "channel_client_resolver",
    "facebook_client",
    "facebook_metrics_source",
    "facebook_publisher",
    "llm",
    "metrics_sources",
    "production_llm",
    "public_source",
    "publisher_factory",
    "quota_tracker",
    "research_collector",
    "secret_store",
    "voice_provider",
    "youtube_credentials",
    "youtube_metrics_source",
    "youtube_publisher",
    "youtube_resources",
]


def _s(settings: Settings | None) -> Settings:
    return settings or get_settings()


# ---------------------------------------------------------------- shared
def secret_store(settings: Settings | None = None) -> SecretStore:
    """The configured secret store (OS keychain by default)."""
    from ytagent.secrets import SecretStore

    s = _s(settings)
    return SecretStore(backend=s.secrets_backend, service=s.keyring_service, file_dir=s.data_dir / "secrets")


def llm(settings: Settings | None = None, *, channel_id: int | None = None) -> LLM:
    """A :class:`~ytagent.llm.ClaudeLLM` whose token cost is written to ``cost_entries`` (category llm)."""
    from ytagent.llm import ClaudeLLM, db_usage_sink

    s = _s(settings)
    return ClaudeLLM(model=s.llm_model, effort=s.llm_effort, server_fallbacks=s.llm_server_fallbacks,
                     usage_sink=db_usage_sink(channel_id))


_llm_unavailable_logged = False


def production_llm(settings: Settings | None = None, *, channel_id: int | None = None) -> LLM | None:
    """:func:`llm` for Module 8 production, or ``None`` when the client cannot be built (no SDK / credentials).

    Production then plans and titles videos deterministically. The reason is logged once per process.
    """
    global _llm_unavailable_logged
    try:
        return llm(settings, channel_id=channel_id)
    except Exception as exc:  # noqa: BLE001 - production must run without the Claude API
        if not _llm_unavailable_logged:
            log.warning("Claude API unavailable (%s: %s); production plans and titles videos without it",
                        type(exc).__name__, exc)
            _llm_unavailable_logged = True
        return None


def voice_provider(settings: Settings | None = None) -> Any:
    """The optional learning-layer voice (Kokoro TTS), or ``None`` when no model is installed."""
    from ytagent.production.audio import get_voice_provider

    return get_voice_provider(_s(settings))


# ---------------------------------------------------------------- YouTube
def quota_tracker(session: Session, settings: Settings | None = None) -> QuotaTracker:
    """Data API quota tracker bound to ``session`` (one Google Cloud project, Pacific-day budget)."""
    from ytagent.platforms.youtube import QuotaTracker

    return QuotaTracker(session, _s(settings).youtube_daily_quota)


def youtube_credentials(channel: Channel | str, settings: Settings | None = None, *, store: Any = None) -> Any:
    """Stored OAuth credentials for a channel (refreshed if needed). Raises ``NotAuthorizedError`` if missing."""
    from ytagent.platforms.youtube import get_credentials

    key = channel if isinstance(channel, str) else channel.key
    return get_credentials(key, store=store or secret_store(settings))


def youtube_resources(channel: Channel | str, settings: Settings | None = None, *, store: Any = None
                      ) -> tuple[Any, Any, Any]:
    """``(credentials, youtube_v3, youtubeAnalytics_v2)`` for a channel."""
    from ytagent.platforms.youtube import build_youtube, build_youtube_analytics

    creds = youtube_credentials(channel, settings, store=store)
    return creds, build_youtube(creds), build_youtube_analytics(creds)


def youtube_publisher(session: Session, channel: Channel, settings: Settings | None = None, *,
                      store: Any = None) -> YouTubePublisher:
    """:class:`YouTubePublisher` for ``channel`` (always uploads private; scheduling refuses while unaudited)."""
    from ytagent.platforms.youtube import YouTubePublisher, build_youtube

    s = _s(settings)
    creds = youtube_credentials(channel, s, store=store)
    return YouTubePublisher(build_youtube(creds), quota_tracker(session, s), api_audited=s.youtube_api_audited,
                            session=session)


def youtube_metrics_source(session: Session, channel: Channel, settings: Settings | None = None, *,
                           store: Any = None) -> YouTubeMetricsSource:
    """:class:`YouTubeMetricsSource` for ``channel`` (Analytics API + Data API for the video list)."""
    from ytagent.platforms.youtube import YouTubeMetricsSource

    s = _s(settings)
    _creds, yt, analytics = youtube_resources(channel, s, store=store)
    return YouTubeMetricsSource(analytics, youtube=yt, quota=quota_tracker(session, s))


def public_source(session: Session | None = None, settings: Settings | None = None, *,
                  channel: Channel | None = None, store: Any = None) -> YouTubePublicSource | None:
    """Read-only public YouTube data for research (never downloads media).

    Uses ``YTAGENT_YOUTUBE_API_KEY`` when set, otherwise the OAuth token of ``channel`` (or of the first
    authorised channel in the database). Returns ``None`` when neither is available; research then runs without
    YouTube charts, outliers and competition data, and says so in its warnings.
    """
    from ytagent.platforms.youtube import NotAuthorizedError, YouTubePublicSource

    s = _s(settings)
    quota = quota_tracker(session, s) if session is not None else None
    if s.youtube_api_key:
        return YouTubePublicSource(api_key=s.youtube_api_key, quota=quota)
    candidates: list[Channel] = [channel] if channel is not None else []
    if not candidates and session is not None:
        from sqlalchemy import select

        candidates = list(session.scalars(select(Channel).order_by(Channel.id)).all())
    for ch in candidates:
        try:
            creds = youtube_credentials(ch, s, store=store)
        except NotAuthorizedError:
            continue
        return YouTubePublicSource(credentials=creds, quota=quota)
    log.info("no YouTube API key or authorised channel: research runs without YouTube data")
    return None


# ---------------------------------------------------------------- Facebook
def facebook_client(page_id: str, settings: Settings | None = None, *, store: Any = None) -> GraphClient:
    """Graph API client for a Page, using the token saved by ``ytagent facebook set-token``."""
    from ytagent.platforms.facebook import GraphClient

    s = _s(settings)
    return GraphClient.from_store(page_id, store or secret_store(s), version=s.meta_graph_version,
                                  app_secret=s.meta_app_secret)


def facebook_publisher(channel: Channel, settings: Settings | None = None, *, store: Any = None
                       ) -> FacebookPublisher | None:
    """:class:`FacebookPublisher` for the channel's Page, or ``None`` when the channel has no Page."""
    if not channel.facebook_page_id:
        return None
    from ytagent.platforms.facebook import FacebookPublisher

    return FacebookPublisher(facebook_client(channel.facebook_page_id, settings, store=store))


def facebook_metrics_source(channel: Channel, settings: Settings | None = None, *, store: Any = None
                            ) -> FacebookMetricsSource | None:
    """:class:`FacebookMetricsSource` for the channel's Page, or ``None`` when the channel has no Page."""
    if not channel.facebook_page_id:
        return None
    from ytagent.platforms.facebook import FacebookMetricsSource

    return FacebookMetricsSource(facebook_client(channel.facebook_page_id, settings, store=store))


# ---------------------------------------------------------------- analytics
@dataclass
class MetricsSourceSpec:
    """A metrics source for one platform of one channel, or the reason it couldn't be built."""

    platform: Platform
    source: MetricsSource | None = None
    error: str | None = None


def metrics_sources(session: Session, channel: Channel, settings: Settings | None = None, *,
                    store: Any = None) -> list[MetricsSourceSpec]:
    """Every metrics source configured for ``channel``. Missing credentials become ``error`` entries, not raises.

    YouTube is included when the channel has a ``youtube_channel_id``; Facebook when it has a ``facebook_page_id``.
    """
    s = _s(settings)
    out: list[MetricsSourceSpec] = []
    if channel.youtube_channel_id:
        try:
            out.append(MetricsSourceSpec(Platform.YOUTUBE, youtube_metrics_source(session, channel, s, store=store)))
        except Exception as exc:  # noqa: BLE001 - reported per platform
            out.append(MetricsSourceSpec(Platform.YOUTUBE, error=f"{type(exc).__name__}: {exc}"))
    if channel.facebook_page_id:
        try:
            out.append(MetricsSourceSpec(Platform.FACEBOOK, facebook_metrics_source(channel, s, store=store)))
        except Exception as exc:  # noqa: BLE001
            out.append(MetricsSourceSpec(Platform.FACEBOOK, error=f"{type(exc).__name__}: {exc}"))
    return out


# ---------------------------------------------------------------- research
def research_collector(settings: Settings | None = None, *, public: PublicVideoSource | None = None) -> Collector:
    """The default research :class:`~ytagent.research.signals.Collector` (close it when done)."""
    from ytagent.research.signals import Collector

    return Collector.default(public_source=public, settings=_s(settings))


# ---------------------------------------------------------------- publishing
def channel_client_resolver(session: Session, settings: Settings | None = None, *, store: Any = None
                            ) -> Callable[[Video, Platform], VideoPublisher | None]:
    """``(video, platform) -> client`` that builds (and caches) the right channel's client on first use.

    Raises the underlying error (e.g. ``NotAuthorizedError``, ``FacebookTokenMissing``) when a channel's
    credentials are missing, so the caller reports it for that platform.
    """
    s = _s(settings)
    cache: dict[tuple[int, Platform], VideoPublisher | None] = {}

    def resolve(video: Video, platform: Platform) -> VideoPublisher | None:
        key = (video.channel_id, platform)
        if key not in cache:
            ch = video.channel
            if platform == Platform.YOUTUBE:
                cache[key] = youtube_publisher(session, ch, s, store=store)
            elif platform == Platform.FACEBOOK:
                cache[key] = facebook_publisher(ch, s, store=store)
            else:  # pragma: no cover - Platform has two members
                cache[key] = None
        return cache[key]

    return resolve


def build_publisher(session: Session, settings: Settings | None = None, *, actor: str | None = None,
                    store: Any = None) -> Publisher:
    """The publishing agent bound to ``session``, with per-channel YouTube / Facebook clients built lazily."""
    from ytagent.publishing.publisher import Publisher

    s = _s(settings)
    return Publisher(session, {}, s, actor or audit.agent("publisher"),
                     resolver=channel_client_resolver(session, s, store=store))


def publisher_factory(settings: Settings | None = None, *, actor: str | None = None
                      ) -> Callable[[Session], Publisher]:
    """``session -> Publisher`` for the approval dashboard (``create_app(publisher_factory=...)``)."""
    s = _s(settings)
    return lambda session: build_publisher(session, s, actor=actor)
