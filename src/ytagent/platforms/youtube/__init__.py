"""YouTube platform layer (Module 1): OAuth, quota accounting, Data API publishing, Analytics, public research.

Typical wiring::

    creds = auth.get_credentials("ai_tech")
    quota = QuotaTracker(session)                       # Pacific-day unit budget
    publisher = YouTubePublisher(auth.build_youtube(creds), quota)
    metrics = YouTubeMetricsSource(auth.build_youtube_analytics(creds), youtube=auth.build_youtube(creds), quota=quota)
    research = YouTubePublicSource.from_settings(quota=quota)

The publisher never makes anything public on its own; callers must pass ``guardrails.assert_publishable`` first.
"""

from ytagent.platforms.youtube._common import parse_duration
from ytagent.platforms.youtube.analytics_api import YouTubeMetricsSource, interpolate_retention
from ytagent.platforms.youtube.auth import (
    SCOPES,
    NotAuthorizedError,
    WrongChannelError,
    authorize,
    build_youtube,
    build_youtube_analytics,
    get_credentials,
    whoami,
)
from ytagent.platforms.youtube.data_api import (
    ApiNotAuditedError,
    ScheduleError,
    UploadError,
    VideoNotFoundError,
    YouTubePublisher,
    list_own_videos,
)
from ytagent.platforms.youtube.public import YouTubePublicSource
from ytagent.platforms.youtube.quota import DEFAULT_UNIT_COSTS, QuotaExceeded, QuotaTracker, pacific_date

__all__ = [
    "SCOPES",
    "DEFAULT_UNIT_COSTS",
    "ApiNotAuditedError",
    "NotAuthorizedError",
    "QuotaExceeded",
    "QuotaTracker",
    "ScheduleError",
    "UploadError",
    "VideoNotFoundError",
    "WrongChannelError",
    "YouTubeMetricsSource",
    "YouTubePublicSource",
    "YouTubePublisher",
    "authorize",
    "build_youtube",
    "build_youtube_analytics",
    "get_credentials",
    "interpolate_retention",
    "list_own_videos",
    "pacific_date",
    "parse_duration",
    "whoami",
]
