"""Prompt builders for the research agent.

The system prompt carries the channel's niche, persona and categories plus the latest playbook version (the
"what works" file Module 7 maintains), and the non-negotiable content rules: original videos only, titles that
match what the video delivers, risks marked rather than hidden.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent.config import ChannelConfig
from ytagent.db.models import PlaybookVersion
from ytagent.research.signals import TrendSignal

MAX_PLAYBOOK_CHARS = 12_000

CONTENT_RULES = """\
Rules you must follow:
- Propose ORIGINAL videos. Other creators' videos are inspiration for topics and packaging only; never suggest
  downloading, re-uploading, compiling or lightly editing someone else's footage.
- Every title option must accurately describe what the video will deliver. No clickbait, no false urgency,
  no claims the video cannot back up, no misleading thumbnails-in-words. Maximum 100 characters, no '<' or '>'.
- The hook is the spoken line for the first five seconds: concrete, specific, and honest.
- Mark risks, never hide them: health or medical claims, war or armed conflict, children, elections, graphic
  violence, or anything likely to get limited ads. Health topics need a qualified reviewer and authoritative
  sources (WHO, NIH, CDC, NHS, peer-reviewed reviews). War topics need two independent named news sources and
  must never use AI-realistic footage.
- Prefer topics a viewer will still search for in six months (evergreen) unless the news value is exceptional.
"""


def latest_playbook(session: Session, channel_id: int) -> PlaybookVersion | None:
    """The highest-version playbook for a channel, or ``None`` if Module 7 hasn't written one yet."""
    return session.scalars(
        select(PlaybookVersion)
        .where(PlaybookVersion.channel_id == channel_id)
        .order_by(PlaybookVersion.version.desc())
        .limit(1)
    ).first()


def _channel_block(cfg: ChannelConfig) -> str:
    lines = [
        f"Channel: {cfg.name} (key: {cfg.key})",
        f"Niche: {cfg.niche}",
        f"Language: {cfg.language}",
    ]
    if cfg.persona.strip():
        lines.append(f"Persona / point of view: {cfg.persona.strip()}")
    if cfg.topic_categories:
        lines.append(f"Topic categories (use these labels): {', '.join(cfg.topic_categories)}")
    flags = []
    if cfg.made_for_kids:
        flags.append("Made for Kids channel (child-directed content only, labelled accordingly)")
    if cfg.health_niche:
        flags.append("health niche (stricter review, authoritative sources mandatory)")
    if cfg.war_niche:
        flags.append("war niche (weighted lower for ads; no AI-realistic footage)")
    if flags:
        lines.append("Channel flags: " + "; ".join(flags))
    return "\n".join(lines)


def _playbook_block(playbook: PlaybookVersion | str | None) -> str:
    if playbook is None:
        return "No channel playbook yet: rely on the channel description and general best practice."
    if isinstance(playbook, PlaybookVersion):
        content, header = playbook.content, f"Channel playbook (version {playbook.version})"
    else:
        content, header = playbook, "Channel playbook"
    content = (content or "").strip()
    if not content:
        return "No channel playbook yet: rely on the channel description and general best practice."
    if len(content) > MAX_PLAYBOOK_CHARS:
        content = content[:MAX_PLAYBOOK_CHARS] + "\n[... truncated]"
    return f"{header} - what has worked on this channel so far:\n<playbook>\n{content}\n</playbook>"


def research_system_prompt(cfg: ChannelConfig, playbook: PlaybookVersion | str | None = None) -> str:
    """System prompt for weekly topic research."""
    return (
        "You are the research agent for a YouTube and Facebook channel. You turn raw trend evidence into a "
        "ranked weekly backlog of original video topics, each with an angle, a hook and honest title options.\n\n"
        f"{_channel_block(cfg)}\n\n{_playbook_block(playbook)}\n\n{CONTENT_RULES}"
    )


def format_signals(signals: Sequence[TrendSignal], max_title: int = 160) -> str:
    """Compact, indexed listing of signals for the prompt: ``[i] source | metric_name=metric | title``."""
    lines = []
    for i, s in enumerate(signals):
        metric = f"{s.metric_name}={s.metric:g}" if s.metric is not None else s.metric_name or "-"
        when = s.published_at.date().isoformat() if s.published_at else "?"
        extra_bits = []
        for k in ("subreddit", "publisher", "channel_title", "views_per_day", "subscribers", "seed_keyword",
                  "num_comments", "spike_ratio", "feed_title"):
            v = s.extra.get(k)
            if v not in (None, ""):
                extra_bits.append(f"{k}={v}")
        extra = f" ({', '.join(extra_bits)})" if extra_bits else ""
        lines.append(f"[{i}] {s.source} | {metric} | {when} | {s.title[:max_title]}{extra}")
    return "\n".join(lines)


def backlog_user_prompt(
    cfg: ChannelConfig,
    signals: Sequence[TrendSignal],
    max_topics: int,
    iso_week: str,
    existing_titles: Sequence[str] = (),
) -> str:
    """User prompt asking for candidate topics from the indexed signals."""
    existing = "\n".join(f"- {t}" for t in existing_titles) or "(none)"
    cats = ", ".join(cfg.topic_categories) or "choose a short category label"
    return f"""\
Week: {iso_week}

Trend evidence collected this week (index in brackets):
{format_signals(signals)}

Topics already in this week's backlog (do not repeat them):
{existing}

Propose up to {max_topics} distinct video topics for this channel. For each topic give:
- title: a short working title for the topic
- category: one of [{cats}]
- angle: what makes our take different and useful (one or two sentences)
- hook: the spoken first-five-seconds line
- title_options: 3 to 5 publishable titles that match what the video delivers (no clickbait)
- evergreen: 0..1, how long the topic stays searchable (1 = years)
- fit: 0..1, how well it fits this channel's niche and persona
- risk_notes: any policy or ad-suitability risk (health, war, children, elections, graphic violence,
  low ad value); empty string if none
- signal_indexes: indexes of the evidence above that support this topic (at least one)
- search_query: a 2-6 word YouTube search query to measure competition for this topic

Skip evidence that doesn't fit the niche. Prefer topics backed by several independent sources."""


def url_analysis_system_prompt(cfg: ChannelConfig | None = None,
                               playbook: PlaybookVersion | str | None = None) -> str:
    """System prompt for paste-a-URL analysis."""
    channel = _channel_block(cfg) if cfg else "No target channel specified: write a niche-neutral brief."
    pb = _playbook_block(playbook) if cfg else ""
    return (
        "You are a YouTube strategy analyst. You explain, from public metadata, statistics and comments only, why "
        "a video is performing, then draft a brief for an ORIGINAL video on the same topic with a clearly different "
        "angle. You never recommend downloading, clipping or re-uploading the analysed video.\n\n"
        f"{channel}\n\n{pb}\n\n{CONTENT_RULES}"
    ).replace("\n\n\n\n", "\n\n")


def url_analysis_user_prompt(video_facts: dict[str, Any], comments: Sequence[str],
                             max_comments: int = 50, max_comment_chars: int = 300) -> str:
    """User prompt with the video's public facts and a sample of top comments."""
    sample = "\n".join(f"- {c.strip()[:max_comment_chars]}" for c in list(comments)[:max_comments] if c.strip())
    return f"""\
Public facts about the video (JSON):
{json.dumps(video_facts, indent=2, default=str, ensure_ascii=False)}

Top comments (sample):
{sample or "(comments unavailable)"}

Return:
- comment_themes: 3-6 short themes in what viewers say (questions, praise, complaints, requests)
- why_it_performs: packaging (title/thumbnail promise), hook, timing (news cycle, seasonality), audience
  (who watches and why) and a one-paragraph summary. Ground every point in the facts above; say when evidence
  is thin.
- brief: an original video on the same topic with a different angle: working_title, angle, differentiation
  (how it differs from the analysed video), 3-5 title_options (no clickbait), hook, outline (5-10 beats),
  claims_to_verify (facts that need a source before scripting), suggested_sources (authoritative sources to
  check, by name and URL where known)
- risk_notes: policy or ad-suitability risks, empty string if none"""


__all__ = [
    "CONTENT_RULES",
    "backlog_user_prompt",
    "format_signals",
    "latest_playbook",
    "research_system_prompt",
    "url_analysis_system_prompt",
    "url_analysis_user_prompt",
]
