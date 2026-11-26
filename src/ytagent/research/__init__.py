"""Module 2: trend and topic research.

* ``signals``     - ``TrendSignal`` and the failure-isolating ``Collector``
* ``sources``     - Google News, Reddit, Wikipedia pageviews, RSS, Google Trends (optional), YouTube chart/outliers
* ``scoring``     - topic score (demand, competition, ad value, evergreen, fit) and keyword risk marking
* ``prompts``     - system/user prompts (channel persona + latest playbook)
* ``backlog``     - ``build_weekly_backlog``: the ranked weekly topic backlog per channel
* ``url_analyzer``- paste-a-URL analysis and original-video brief

Other creators' videos are analysed from public metadata only, never downloaded.
"""

from ytagent.research.backlog import BacklogResult, build_weekly_backlog, iso_week_label, week_topics
from ytagent.research.scoring import TopicWeights, assess_risk, detect_risk, score_topic
from ytagent.research.signals import CollectionResult, Collector, TrendSignal
from ytagent.research.url_analyzer import (
    InvalidYouTubeURL,
    UrlAnalysis,
    VideoNotFound,
    analyze_url,
    parse_youtube_url,
    save_as_topic,
)

__all__ = [
    "BacklogResult",
    "CollectionResult",
    "Collector",
    "InvalidYouTubeURL",
    "TopicWeights",
    "TrendSignal",
    "UrlAnalysis",
    "VideoNotFound",
    "analyze_url",
    "assess_risk",
    "build_weekly_backlog",
    "detect_risk",
    "iso_week_label",
    "parse_youtube_url",
    "save_as_topic",
    "score_topic",
    "week_topics",
]
