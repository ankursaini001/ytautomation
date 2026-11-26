"""Facebook Page platform layer: Graph client, publisher (Page videos + Reels), insights, earnings import.

Facebook video metrics from :class:`FacebookMetricsSource` are LIFETIME CUMULATIVE totals as of ``row.day``;
the analytics sync converts them to daily deltas. See :mod:`ytagent.platforms.facebook.metrics`.
"""

from ytagent.platforms.facebook.dashboard_import import ImportResult, import_earnings_csv
from ytagent.platforms.facebook.graph import FacebookAPIError, FacebookTokenMissing, GraphClient
from ytagent.platforms.facebook.metrics import (
    DEFAULT_CHANNEL_METRICS,
    DEFAULT_VIDEO_METRICS,
    FacebookMetricsSource,
    MetricSpec,
)
from ytagent.platforms.facebook.publisher import (
    MAX_SCHEDULE_AHEAD,
    MIN_SCHEDULE_LEAD,
    REELS_MAX_SECONDS,
    SYNTHETIC_DISCLOSURE,
    FacebookCancelError,
    FacebookPublisher,
    FacebookScheduleError,
    FacebookUploadError,
    build_upload_request,
    publish_approved_video,
)

__all__ = [
    "DEFAULT_CHANNEL_METRICS",
    "DEFAULT_VIDEO_METRICS",
    "MAX_SCHEDULE_AHEAD",
    "MIN_SCHEDULE_LEAD",
    "REELS_MAX_SECONDS",
    "SYNTHETIC_DISCLOSURE",
    "FacebookAPIError",
    "FacebookCancelError",
    "FacebookMetricsSource",
    "FacebookPublisher",
    "FacebookScheduleError",
    "FacebookTokenMissing",
    "FacebookUploadError",
    "GraphClient",
    "ImportResult",
    "MetricSpec",
    "build_upload_request",
    "import_earnings_csv",
    "publish_approved_video",
]
