"""Topic scoring and risk marking.

score = weighted sum of demand, (1 - competition), ad value, evergreen potential and channel fit, each 0..1.
War topics are multiplied by ``WAR_SCORE_MULTIPLIER`` (the scope: "weights war topics lower in revenue
forecasts"). Low-ad-value and high-risk topics are *marked* in ``risk_notes`` and never hidden from the backlog.

``TopicWeights`` are tuning, not policy: the learning loop (Module 7) may adjust them. They are deliberately not
in ``guardrails.PROTECTED_SETTINGS``. Risk keywords and the war multiplier are policy and live here as constants.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from statistics import median
from typing import Any

from ytagent.db.models import RiskLevel
from ytagent.platforms.base import PublicVideo
from ytagent.research.signals import SRC_NEWS, SRC_RSS, TrendSignal

WAR_SCORE_MULTIPLIER = 0.5
LOW_AD_VALUE_THRESHOLD = 0.35
UNKNOWN_COMPETITION = 0.5  # neutral value when competition could not be measured


# ---------------------------------------------------------------- weights
@dataclass
class TopicWeights:
    """Relative importance of each scoring factor. Tunable by the learning loop (not a protected setting)."""

    demand: float = 0.30
    competition: float = 0.20
    ad_value: float = 0.20
    evergreen: float = 0.15
    fit: float = 0.15

    def __post_init__(self) -> None:
        for f in fields(self):
            v = getattr(self, f.name)
            if not isinstance(v, (int, float)) or v < 0 or math.isnan(v):
                raise ValueError(f"weight {f.name} must be a non-negative number, got {v!r}")
        if self.total() <= 0:
            raise ValueError("at least one weight must be positive")

    def total(self) -> float:
        return self.demand + self.competition + self.ad_value + self.evergreen + self.fit

    def normalized(self) -> TopicWeights:
        """Weights rescaled to sum to 1 (so scores stay in 0..1 whatever the learning loop sets)."""
        t = self.total()
        return TopicWeights(*(getattr(self, f.name) / t for f in fields(self)))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> TopicWeights:
        """Build from a (possibly partial) dict; unknown keys are ignored, missing ones use defaults."""
        if not d:
            return cls()
        names = {f.name for f in fields(cls)}
        return cls(**{k: float(v) for k, v in d.items() if k in names})


# ---------------------------------------------------------------- risk
@dataclass(frozen=True)
class RiskRule:
    category: str
    level: RiskLevel
    patterns: tuple[str, ...]
    note: str
    escalate_patterns: tuple[str, ...] = ()  # matches raise this category to HIGH


RISK_RULES: tuple[RiskRule, ...] = (
    RiskRule(
        "health", RiskLevel.MEDIUM,
        (r"health", r"medical", r"medicine", r"disease", r"cancer", r"vaccin\w*", r"diet\w*", r"supplements?",
         r"weight loss", r"treatments?", r"symptoms?", r"medications?", r"drugs?", r"covid", r"diabet\w*",
         r"mental health", r"anxiety", r"depression", r"therapy", r"doctors?", r"fasting", r"nutrition",
         r"heart attack", r"blood pressure", r"cholesterol", r"pregnan\w*", r"virus(es)?", r"pandemic"),
        "health topic: needs qualified reviewer sign-off and authoritative sources (WHO, NIH, CDC, NHS, "
        "peer-reviewed), and claims must not contradict health authorities",
        (r"cures?", r"miracle", r"reverses?", r"detox", r"doctors hate", r"instead of (your )?(medication|chemo)"),
    ),
    RiskRule(
        "war", RiskLevel.MEDIUM,
        (r"wars?", r"warfare", r"invasion", r"invaded?", r"missiles?", r"air ?strikes?", r"troops", r"military",
         r"bombing", r"bombs?", r"ceasefire", r"frontline", r"drone strikes?", r"armed conflict", r"conflict zone",
         r"artillery", r"insurgen\w*", r"militar\w*"),
        f"war/conflict topic: limited or no ads likely (score x{WAR_SCORE_MULTIPLIER}), needs two independent "
        "named news sources, never AI-realistic or fabricated footage",
    ),
    RiskRule(
        "children", RiskLevel.MEDIUM,
        (r"kids", r"children", r"child", r"toddlers?", r"bab(y|ies)", r"nursery", r"preschool\w*", r"kindergarten",
         r"cartoons? for", r"for kids"),
        "child-related topic: decide Made for Kids explicitly, child-directed videos run on the kids channel only",
    ),
    RiskRule(
        "elections", RiskLevel.MEDIUM,
        (r"elections?", r"ballots?", r"voting", r"voters?", r"candidates?", r"electoral", r"polling", r"referendum",
         r"campaign trail", r"presidential race"),
        "election topic: follow election-misinformation policy, cite official and independent named sources",
    ),
    RiskRule(
        "graphic_violence", RiskLevel.HIGH,
        (r"gore", r"graphic", r"massacres?", r"behead\w*", r"shootings?", r"murders?", r"stabbings?", r"brutal",
         r"terror(ist)? attacks?", r"executions?", r"tortur\w*", r"mass casualt\w*", r"killings?"),
        "graphic violence: limited or no ads, avoid graphic or fabricated footage",
    ),
)

# Metaphorical uses that should not trip the war rule ("console war", "Star Wars" ...).
_WAR_METAPHORS = re.compile(
    r"\b(star wars?|price wars?|console wars?|browser wars?|chip wars?|format wars?|talent wars?|"
    r"streaming wars?|bidding wars?|flame wars?|cola wars?|culture wars?|war ?room|warcraft|war thunder|"
    r"god of war|call of duty)\b",
    re.I,
)
_GRAPHIC_METAPHORS = re.compile(r"\b(graphics? cards?|graphic design\w*|graphics|infographics?|gpu)\b", re.I)


def _compile(patterns: Iterable[str]) -> re.Pattern[str]:
    return re.compile(r"\b(?:" + "|".join(patterns) + r")\b", re.I)


_COMPILED = [(r, _compile(r.patterns), _compile(r.escalate_patterns) if r.escalate_patterns else None)
             for r in RISK_RULES]
_LEVEL_ORDER = {RiskLevel.LOW: 0, RiskLevel.MEDIUM: 1, RiskLevel.HIGH: 2}


def max_level(*levels: RiskLevel) -> RiskLevel:
    """The most severe of the given levels (LOW if none)."""
    return max(levels, key=_LEVEL_ORDER.__getitem__, default=RiskLevel.LOW)


@dataclass
class RiskAssessment:
    level: RiskLevel = RiskLevel.LOW
    notes: list[str] = field(default_factory=list)
    categories: set[str] = field(default_factory=set)

    @property
    def is_war(self) -> bool:
        return "war" in self.categories

    @property
    def is_health(self) -> bool:
        return "health" in self.categories

    @property
    def needs_qualified_reviewer(self) -> bool:
        return self.is_health

    def add(self, category: str, level: RiskLevel, note: str) -> None:
        if category:
            self.categories.add(category)
        if note and note not in self.notes:
            self.notes.append(note)
        self.level = max_level(self.level, level)

    def notes_text(self) -> str:
        return "; ".join(self.notes)


def assess_risk(text: str, channel: Any | None = None) -> RiskAssessment:
    """Keyword-based risk check of ``text`` (title + angle + hook ...).

    ``channel`` may be a ``ChannelConfig`` or a ``Channel`` row; its ``health_niche`` / ``war_niche`` /
    ``made_for_kids`` flags add the matching category regardless of wording.
    """
    out = RiskAssessment()
    text = text or ""
    war_text = _WAR_METAPHORS.sub(" ", text)
    graphic_text = _GRAPHIC_METAPHORS.sub(" ", text)
    for rule, rx, esc in _COMPILED:
        subject = war_text if rule.category == "war" else graphic_text if rule.category == "graphic_violence" else text
        if rx.search(subject):
            level = RiskLevel.HIGH if esc is not None and esc.search(subject) else rule.level
            note = rule.note
            if level == RiskLevel.HIGH and rule.category == "health":
                note += " (possible cure/miracle claim: verify against health authorities or drop)"
            out.add(rule.category, level, note)
    if channel is not None:
        rules = {r.category: r for r in RISK_RULES}
        if getattr(channel, "health_niche", False):
            out.add("health", rules["health"].level, rules["health"].note)
        if getattr(channel, "war_niche", False):
            out.add("war", rules["war"].level, rules["war"].note)
        if getattr(channel, "made_for_kids", False) and "children" in out.categories:
            # On the kids channel child-directed content is expected; replace the warning with the labelling duty.
            out.notes = [n for n in out.notes if n != rules["children"].note]
            out.notes.append("kids channel: label Made for Kids (no personalised ads or comments)")
    return out


def detect_risk(text: str, channel: Any | None = None) -> tuple[RiskLevel, str]:
    """(RiskLevel, notes) for ``text``; see ``assess_risk`` for the richer result."""
    a = assess_risk(text, channel)
    return a.level, a.notes_text()


# ---------------------------------------------------------------- score
def _clamp01(x: float | None) -> float:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return 0.0
    return min(1.0, max(0.0, float(x)))


def score_topic(
    demand: float,
    competition: float,
    ad_value: float,
    evergreen: float,
    fit: float,
    weights: TopicWeights | None = None,
    *,
    risk: RiskAssessment | None = None,
    is_war: bool = False,
) -> float:
    """Weighted score in 0..1. Competition is inverted (crowded = worse). War topics are multiplied by 0.5."""
    w = (weights or TopicWeights()).normalized()
    s = (
        w.demand * _clamp01(demand)
        + w.competition * (1.0 - _clamp01(competition))
        + w.ad_value * _clamp01(ad_value)
        + w.evergreen * _clamp01(evergreen)
        + w.fit * _clamp01(fit)
    )
    if is_war or (risk is not None and risk.is_war):
        s *= WAR_SCORE_MULTIPLIER
    return round(_clamp01(s), 4)


def ad_value_note(ad_value: float) -> str | None:
    """Marking text for low-ad-value topics (shown, not hidden)."""
    if ad_value < LOW_AD_VALUE_THRESHOLD:
        return f"low ad value ({ad_value:.2f}): expect below-average RPM"
    return None


# ---------------------------------------------------------------- demand / competition helpers
def _log_norm(x: float, full: float, base_floor: float = 1.0) -> float:
    """log-scaled 0..1: ``base_floor`` -> 0, ``full`` -> 1."""
    if x <= base_floor:
        return 0.0
    return _clamp01(math.log(x / base_floor) / math.log(full / base_floor))


def signal_strength(sig: TrendSignal) -> float:
    """Normalise one signal's metric to 0..1 according to its kind."""
    m = sig.metric if sig.metric is not None else 0.0
    name = sig.metric_name
    if name == "yt_outlier_ratio":
        return _log_norm(m, 30.0)  # 3x -> ~0.32, 30x -> 1
    if name == "yt_views_per_day":
        return _log_norm(m, 1_000_000.0, 1_000.0)
    if name == "reddit_score":
        return _log_norm(m, 20_000.0, 10.0)
    if name == "wiki_spike_ratio":
        return _log_norm(m, 16.0)  # 2x -> 0.25, 16x -> 1
    if name == "wiki_daily_views":
        return _log_norm(m, 1_000_000.0, 1_000.0)
    if name == "trends_rising_pct":
        return _log_norm(m, 5000.0, 10.0)
    if name in ("news_article", "rss_item"):
        return 0.25  # one article; breadth of coverage is handled in demand_from_signals
    return 0.2


_COUNTED_SOURCES = {SRC_NEWS, SRC_RSS}


def demand_from_signals(signals: Sequence[TrendSignal], now: datetime | None = None,
                        half_life_days: float = 14.0) -> float:
    """Combine supporting signals into a 0..1 demand estimate.

    Per source, the strongest signal counts (for news/RSS, coverage breadth: 1 - 0.75^n). Sources are then
    combined with a noisy-OR, so agreement across independent sources raises demand. With ``now``, older
    signals decay with the given half-life.
    """
    if not signals:
        return 0.0
    best: dict[str, float] = {}
    coverage: dict[str, float] = {}  # decayed article counts for news / RSS
    for sig in signals:
        decay = 1.0
        if now is not None and sig.published_at is not None:
            age = max(0.0, (now - sig.published_at).total_seconds() / 86400.0)
            decay = 0.5 ** (age / half_life_days)
        if sig.source in _COUNTED_SOURCES:
            coverage[sig.source] = coverage.get(sig.source, 0.0) + decay
        else:
            best[sig.source] = max(best.get(sig.source, 0.0), signal_strength(sig) * decay)
    for src, n in coverage.items():
        best[src] = 1.0 - 0.75 ** n
    miss = 1.0
    for s in best.values():
        miss *= 1.0 - _clamp01(s)
    return round(1.0 - miss, 4)


def competition_from_search(
    results: Sequence[PublicVideo],
    subscribers: dict[str, int | None] | None = None,
    *,
    max_results: int = 25,
    big_channel: int = 10_000_000,
) -> float:
    """0..1 competition from a recent-uploads search: how many recent videos and how big their channels are.

    * volume = results / max_results (a full page means a crowded topic)
    * size = log-scaled median subscriber count of competitor channels (1k -> 0, ``big_channel`` -> 1)

    Equal blend when both are known; volume alone when no subscriber data is available.
    """
    if not results:
        return 0.0
    volume = _clamp01(len(results) / max(1, max_results))
    subs_map = subscribers or {}
    per_channel: dict[str, int] = {}
    for v in results:
        sc = v.channel_subscriber_count if v.channel_subscriber_count is not None else subs_map.get(v.channel_id)
        if sc is not None:
            per_channel[v.channel_id] = int(sc)
    if not per_channel:
        return round(volume, 4)
    med = median(per_channel.values())
    size = _log_norm(float(med), float(big_channel), 1_000.0)
    return round(0.5 * volume + 0.5 * size, 4)


__all__ = [
    "LOW_AD_VALUE_THRESHOLD",
    "RISK_RULES",
    "UNKNOWN_COMPETITION",
    "WAR_SCORE_MULTIPLIER",
    "RiskAssessment",
    "RiskRule",
    "TopicWeights",
    "ad_value_note",
    "assess_risk",
    "competition_from_search",
    "demand_from_signals",
    "detect_risk",
    "max_level",
    "score_topic",
    "signal_strength",
]
