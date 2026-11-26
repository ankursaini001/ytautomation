"""Runtime settings (.env / environment) and per-channel configuration (channels.yaml).

Two sources, two owners:

* ``Settings`` – process-level knobs (DB URL, API model, paths). Read from ``YTAGENT_*`` env vars / ``.env``.
* ``ChannelConfig`` – one entry per channel in ``config/channels.yaml``. This file is edited by a human only.
  It holds the protected settings the self-improvement loop may never change (upload caps, Made for Kids,
  niche risk flags). See ``ytagent.guardrails``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="YTAGENT_", env_file=".env", extra="ignore")

    # Storage
    database_url: str = f"sqlite:///{(PROJECT_ROOT / 'data' / 'ytagent.db').as_posix()}"
    data_dir: Path = PROJECT_ROOT / "data"
    channels_file: Path = PROJECT_ROOT / "config" / "channels.yaml"

    # LLM (Claude API). Credentials resolve via ANTHROPIC_API_KEY / `ant auth login`.
    llm_model: str = "claude-opus-5-5"
    llm_effort: Literal["low", "medium", "high", "xhigh", "max"] = "high"
    llm_server_fallbacks: bool = True  # server-side refusal fallback (beta)

    # Google / YouTube
    google_client_secrets_file: Path = PROJECT_ROOT / "config" / "client_secret.json"
    youtube_api_key: str | None = None  # optional: public reads (charts, search) without OAuth
    youtube_daily_quota: int = 10_000
    # API uploads may go public/scheduled. Google lifted the private-only lock for unaudited API projects on
    # 2026-11-02 (YouTube Data API revision history). Set False to force the manual Studio-upload path.
    youtube_api_audited: bool = True

    # Meta / Facebook
    meta_app_id: str | None = None
    meta_app_secret: str | None = None
    meta_graph_version: str = "v21.0"

    # Secrets
    secrets_backend: Literal["keyring", "file"] = "keyring"
    keyring_service: str = "ytagent"

    # Approval dashboard
    dashboard_host: str = "127.0.0.1"
    dashboard_port: int = 8765
    approver_name: str = "owner"  # recorded on approvals made through the dashboard
    dashboard_token: str | None = None  # YTAGENT_DASHBOARD_TOKEN; required for a non-loopback bind

    # Background scheduler (`ytagent scheduler run`): IANA zone for job times; None = the machine's local zone
    scheduler_timezone: str | None = None

    # Optional Telegram approval bot (Phase 2)
    telegram_bot_token: str | None = None
    telegram_chat_id: str | None = None

    # Research
    http_user_agent: str = "ytagent/0.1 (content research bot)"
    reddit_user_agent: str = "ytagent/0.1"

    # Production (Module 8: code-made animations)
    render_encoder: Literal["libx264", "h264_qsv", "h264_nvenc"] = "libx264"
    render_crf: int = 18  # libx264 quality (lower = better); QSV/NVENC use an equivalent setting
    render_preset: str = "veryfast"
    render_workers: int = 1  # Shorts rendered in parallel processes
    font_path: Path | None = None  # optional .ttf/.otf for on-screen text (e.g. an OFL rounded font)
    voice_model_dir: Path = PROJECT_ROOT / "data" / "models" / "voice"  # optional Kokoro TTS model files
    voice_name: str = "af_heart"  # Kokoro voice id (American English)

    @property
    def production_dir(self) -> Path:
        return self.data_dir / "production"

    def ensure_dirs(self) -> None:
        for sub in ("", "exports", "media", "policy_snapshots", "reports", "production", "production/cache"):
            (self.data_dir / sub).mkdir(parents=True, exist_ok=True)


class UploadCaps(BaseModel):
    """Hard daily caps. Changed only by a human editing channels.yaml (see guardrails)."""

    long_per_day: int = Field(1, ge=0)
    shorts_per_day: int = Field(2, ge=0)


class ResearchSources(BaseModel):
    youtube_regions: list[str] = Field(default_factory=lambda: ["US"])
    youtube_category_ids: list[str] = Field(default_factory=list)  # e.g. "28" Science & Technology
    seed_keywords: list[str] = Field(default_factory=list)
    subreddits: list[str] = Field(default_factory=list)
    news_queries: list[str] = Field(default_factory=list)
    rss_feeds: list[str] = Field(default_factory=list)  # e.g. NASA / ESA feeds for the space niche
    wikipedia_project: str = "en.wikipedia"
    use_google_trends: bool = False  # pytrends is a fragile, unofficial fallback


class ProductionConfig(BaseModel):
    """Module 8: code-made satisfying / sensory Shorts and the weekly landscape compilation.

    Human-owned like the rest of channels.yaml. The agent reads it and never writes it.
    """

    enabled: bool = True
    # template key -> base weight. Empty = every registered template allowed on this channel
    # (kid_safe templates only on a Made for Kids channel). The bandit multiplies these by measured performance.
    templates: dict[str, float] = Field(default_factory=dict)
    shorts_per_day: int = Field(1, ge=0)  # how many Shorts to produce per day (publishing is still capped by caps)
    short_duration_s: tuple[float, float] = (30.0, 58.0)
    fps: int = Field(60, ge=24, le=60)
    # Human declaration: do these code-made videos contain *realistic* synthetic media (YouTube's AI disclosure)?
    # Stylised physics animations normally do not. None = undecided -> production refuses to queue videos.
    contains_synthetic_media: bool | None = None
    voice: bool = True  # learning-layer voice (counting / colour names) when a TTS model is installed
    music_bed: bool = True  # quiet background music under the physics sounds
    series: dict[str, str] = Field(default_factory=dict)  # template key -> series name, e.g. "Ball Escape"
    weekly_compilation: bool = True  # one landscape long-form video built from the week's Shorts
    compilation_weekday: int = Field(5, ge=0, le=6)  # 0 = Monday ... 5 = Saturday (channel-local)
    compilation_rerender_landscape: bool = True  # re-render each scene at 16:9 (False = pillarbox the 9:16 file)
    produce_days_ahead: int = Field(1, ge=0, le=7)  # render tomorrow's Shorts today so there is time to review

    @field_validator("short_duration_s")
    @classmethod
    def _valid_duration(cls, v: tuple[float, float]) -> tuple[float, float]:
        lo, hi = v
        if not (5 <= lo <= hi <= 180):
            raise ValueError("short_duration_s must satisfy 5 <= min <= max <= 180 (YouTube Shorts limit)")
        return v


class ChannelConfig(BaseModel):
    key: str = Field(pattern=r"^[a-z0-9_\-]+$")
    name: str
    niche: str
    persona: str = ""  # fixed persona / point of view so videos don't read as templated
    language: str = "en"
    timezone: str = "UTC"
    youtube_channel_id: str | None = None
    facebook_page_id: str | None = None
    youtube_category_id: str = "28"
    made_for_kids: bool = False  # kids content runs on its own channel (Module 8)
    health_niche: bool = False  # stricter review: authoritative sources + reviewer sign-off
    war_niche: bool = False  # weighted lower, never AI-realistic footage
    relative_ad_value: float = Field(0.5, ge=0.0, le=1.0)  # replaced by measured RPM after ~60 days
    topic_categories: list[str] = Field(default_factory=list)
    caps: UploadCaps = Field(default_factory=UploadCaps)
    publish_slots: list[str] = Field(default_factory=lambda: ["15:00"])  # local HH:MM, tuned later
    shorts_publish_slots: list[str] = Field(default_factory=list)  # Shorts-only slots; empty = publish_slots
    long_publish_slots: list[str] = Field(default_factory=list)  # long-form-only slots; empty = publish_slots
    research: ResearchSources = Field(default_factory=ResearchSources)
    production: ProductionConfig | None = None  # Module 8 code-made animations; None = not a production channel

    def slots_for(self, is_short: bool) -> list[str]:
        """Publish slots for a format, falling back to ``publish_slots``."""
        specific = self.shorts_publish_slots if is_short else self.long_publish_slots
        return list(specific or self.publish_slots)

    @field_validator("timezone")
    @classmethod
    def _valid_tz(cls, v: str) -> str:
        ZoneInfo(v)  # raises if unknown
        return v

    @field_validator("publish_slots", "shorts_publish_slots", "long_publish_slots")
    @classmethod
    def _valid_slots(cls, v: list[str]) -> list[str]:
        for slot in v:
            hh, mm = slot.split(":")
            if not (0 <= int(hh) < 24 and 0 <= int(mm) < 60):
                raise ValueError(f"bad publish slot {slot!r}")
        return v

    @model_validator(mode="after")
    def _kids_not_mixed(self) -> ChannelConfig:
        if self.made_for_kids and (self.health_niche or self.war_niche):
            raise ValueError("a Made for Kids channel cannot also be a health or war channel")
        if self.production and self.production.shorts_per_day > self.caps.shorts_per_day:
            raise ValueError(
                f"production.shorts_per_day ({self.production.shorts_per_day}) exceeds caps.shorts_per_day "
                f"({self.caps.shorts_per_day}); raise the cap deliberately or produce fewer"
            )
        return self

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)


class ChannelsFile(BaseModel):
    channels: list[ChannelConfig]

    @model_validator(mode="after")
    def _unique_keys(self) -> ChannelsFile:
        keys = [c.key for c in self.channels]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate channel keys in channels.yaml")
        return self


def load_api_env(paths: tuple[Path, ...] | None = None) -> list[str]:
    """Copy ``ANTHROPIC_*`` variables from ``.env`` files into the process environment (real env vars win).

    ``Settings`` only reads ``YTAGENT_*`` names, but the Claude SDK reads ``ANTHROPIC_API_KEY`` from the
    environment, so a key placed in ``.env`` would otherwise never reach it. Returns the names that were set
    (never the values).
    """
    import os

    from dotenv import dotenv_values

    if paths is None:
        paths = (Path.cwd() / ".env", PROJECT_ROOT / ".env")
    loaded: list[str] = []
    for path in dict.fromkeys(paths):
        if not path.is_file():
            continue
        for name, value in dotenv_values(path).items():
            if name.startswith("ANTHROPIC_") and value and not os.environ.get(name):
                os.environ[name] = value
                loaded.append(name)
    return loaded


@lru_cache
def get_settings() -> Settings:
    return Settings()


def load_channels(path: Path | None = None) -> list[ChannelConfig]:
    path = path or get_settings().channels_file
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Copy config/channels.example.yaml to config/channels.yaml and edit it."
        )
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return ChannelsFile.model_validate(raw).channels


def get_channel_config(key: str, path: Path | None = None) -> ChannelConfig:
    for ch in load_channels(path):
        if ch.key == key:
            return ch
    raise KeyError(f"channel {key!r} not in channels.yaml")
