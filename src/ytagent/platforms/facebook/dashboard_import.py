"""Import Facebook Professional Dashboard earnings exports (Module 1).

The Graph API does not expose every earnings figure, so the scope calls for importing the scheduled CSV export
from the Professional Dashboard. Meta changes the export's column names from time to time, so headers are
matched loosely (case-insensitive, BOM stripped, punctuation ignored):

=================  ==========================================================================
date               "Date", "Day", "Earnings date", "Date (UTC)" ...
video / post id    "Video ID", "Asset ID", "Content ID", "Post ID" (``<page>_<post>`` ids also tried by suffix)
title              "Title", "Video title", "Post title" ... (informational only)
earnings           "Approximate earnings", "Estimated earnings", "Earnings", "Revenue" ... (may carry
                   the currency, e.g. "Approximate earnings (USD)")
currency           "Currency"
=================  ==========================================================================

Rows whose id matches ``Video.facebook_video_id`` on this channel set ``DailyMetric(platform=facebook)
.estimated_revenue`` for that day (other metric fields are left untouched). ``ChannelDailyMetric.estimated_revenue``
for each day in the file is set to the Page's **total** earnings that day: video-attributed rows plus rows with no
id or an id that matches no video (bonuses, deleted videos). That matches the reports' rule, used for YouTube as
well, that the channel row is the channel total and per-video rows are a breakdown of it. Values are set, not
added, so re-importing the same file is idempotent. Non-USD rows are skipped with a warning: no FX conversion is
guessed.
"""

from __future__ import annotations

import csv
import hashlib
import io
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.db.models import Channel, ChannelDailyMetric, DailyMetric, Platform, Video

_DATE_KEYS = ("date", "day", "earnings date", "date utc", "date pt", "reporting date", "period")
_ID_KEYS = ("video id", "video asset id", "asset id", "content id", "media id", "post id", "reel id", "id")
_TITLE_KEYS = ("title", "video title", "post title", "content title", "reel title", "description")
_EARN_KEYS = (
    "approximate earnings", "estimated earnings", "earnings", "approximate revenue", "estimated revenue",
    "revenue", "total earnings", "content monetization earnings",
)
_CURRENCY_KEYS = ("currency", "currency code")

_DATE_FORMATS_MDY = ("%m/%d/%Y", "%m/%d/%y", "%m-%d-%Y")
_DATE_FORMATS_DMY = ("%d/%m/%Y", "%d/%m/%y", "%d-%m-%Y")
_DATE_FORMATS_TEXT = ("%Y-%m-%d", "%Y/%m/%d", "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y", "%Y%m%d")

_SYMBOL_CURRENCY = {"$": "USD", "€": "EUR", "£": "GBP", "₹": "INR", "¥": "JPY", "₩": "KRW", "R$": "BRL"}
_HEADER_CURRENCY = re.compile(r"\(([A-Za-z]{3})\)|\b([A-Z]{3})\b")


@dataclass
class ImportResult:
    rows: int = 0  # data rows read from the file
    matched_videos: int = 0  # distinct videos whose DailyMetric revenue was set
    channel_rows: int = 0  # ChannelDailyMetric rows written
    skipped: int = 0  # rows skipped (bad date, bad amount, non-USD ...)
    warnings: list[str] = field(default_factory=list)


def _norm(header: str) -> str:
    h = header.replace("﻿", "").strip().lower()
    h = re.sub(r"[_\-]+", " ", h)
    h = re.sub(r"\(.*?\)", "", h)  # drop "(USD)", "(UTC)"
    h = re.sub(r"[^a-z0-9 ]+", " ", h)
    return re.sub(r"\s+", " ", h).strip()


def _find(headers: dict[str, str], keys: tuple[str, ...], *, loose: bool = True) -> str | None:
    """Return the original header matching the first key: exact normalised match first, then containment."""
    for k in keys:
        for orig, n in headers.items():
            if n == k:
                return orig
    if loose:
        for k in keys:
            if len(k) < 3 or k == "id":
                continue
            for orig, n in headers.items():
                if k in n:
                    return orig
    return None


def _parse_date(value: str, dayfirst: bool) -> date | None:
    v = (value or "").strip()
    if not v:
        return None
    if re.match(r"^\d{4}-\d{2}-\d{2}[T ]", v):
        v = v[:10]
    formats = _DATE_FORMATS_TEXT + (_DATE_FORMATS_DMY if dayfirst else _DATE_FORMATS_MDY)
    for fmt in formats:
        try:
            return datetime.strptime(v, fmt).date()
        except ValueError:
            continue
    return None


def _parse_amount(value: str) -> tuple[float | None, str | None]:
    """Return (amount, currency-from-symbol). Handles "$1,234.56", "1234.56 USD", "(12.00)"."""
    v = (value or "").strip()
    if not v or v in {"-", "--", "n/a", "N/A"}:
        return None, None
    currency = None
    for sym in sorted(_SYMBOL_CURRENCY, key=len, reverse=True):
        if sym in v:
            currency = _SYMBOL_CURRENCY[sym]
            v = v.replace(sym, "")
            break
    m = re.search(r"\b([A-Za-z]{3})\b", v)
    if m:
        currency = currency or m.group(1).upper()
        v = v.replace(m.group(0), "")
    negative = v.strip().startswith("(") and v.strip().endswith(")")
    v = re.sub(r"[()\s]", "", v).replace(",", "")
    try:
        amount = float(v)
    except ValueError:
        return None, currency
    return (-amount if negative else amount), currency


def _header_currency(header: str) -> str | None:
    m = _HEADER_CURRENCY.search(header.replace("﻿", ""))
    if not m:
        return None
    return (m.group(1) or m.group(2)).upper()


def _sniff_dialect(sample: str) -> type[csv.Dialect] | csv.Dialect:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t")
    except csv.Error:
        return csv.excel


def import_earnings_csv(
    session: Session,
    channel: Channel,
    path: str | Path,
    actor: str,
    *,
    dayfirst: bool = False,
) -> ImportResult:
    """Import a Professional Dashboard earnings CSV into ``DailyMetric`` / ``ChannelDailyMetric``.

    Args:
        session: open DB session (flushed, not committed).
        channel: the channel whose Facebook Page the export belongs to.
        path: CSV file path.
        actor: audit actor (``human:<name>`` for a manual import, ``agent:<module>`` for a scheduled one).
        dayfirst: parse ambiguous slash dates as D/M/Y instead of the US M/D/Y default.

    Raises:
        ValueError: no date or earnings column could be identified.
    """
    if not actor:
        raise ValueError("actor is required for the audit log")
    p = Path(path)
    raw_bytes = p.read_bytes()
    text = raw_bytes.decode("utf-8-sig", errors="replace").lstrip("﻿")
    reader = csv.DictReader(io.StringIO(text), dialect=_sniff_dialect(text[:4096]))
    if not reader.fieldnames:
        raise ValueError(f"{p.name}: empty file or no header row")
    headers = {h: _norm(h) for h in reader.fieldnames if h is not None}

    date_col = _find(headers, _DATE_KEYS)
    earn_col = _find(headers, _EARN_KEYS)
    if not date_col or not earn_col:
        raise ValueError(
            f"{p.name}: could not identify the date and earnings columns in headers {list(headers)}"
        )
    id_col = _find({h: n for h, n in headers.items() if h not in (date_col, earn_col)}, _ID_KEYS)
    title_col = _find({h: n for h, n in headers.items() if h not in (date_col, earn_col, id_col)}, _TITLE_KEYS)
    cur_col = _find(headers, _CURRENCY_KEYS, loose=False)
    header_currency = _header_currency(earn_col)

    videos = {
        v.facebook_video_id: v
        for v in session.scalars(
            select(Video).where(Video.channel_id == channel.id, Video.facebook_video_id.is_not(None))
        )
    }

    result = ImportResult()
    per_video: dict[tuple[int, date], float] = defaultdict(float)
    per_channel: dict[date, float] = defaultdict(float)  # daily TOTAL: attributed + unattributed
    unattributed: dict[date, float] = defaultdict(float)
    warned_currencies: set[str] = set()

    for lineno, row in enumerate(reader, start=2):
        if not any((v or "").strip() for v in row.values() if isinstance(v, str)):
            continue
        result.rows += 1
        day = _parse_date(row.get(date_col) or "", dayfirst)
        if day is None:
            result.skipped += 1
            result.warnings.append(f"line {lineno}: unparseable date {row.get(date_col)!r}; skipped")
            continue
        amount, sym_currency = _parse_amount(row.get(earn_col) or "")
        if amount is None:
            result.skipped += 1
            result.warnings.append(f"line {lineno}: unparseable earnings {row.get(earn_col)!r}; skipped")
            continue
        currency = ((row.get(cur_col) or "").strip().upper() if cur_col else "") or sym_currency or header_currency
        if currency and currency != "USD":
            result.skipped += 1
            if currency not in warned_currencies:
                warned_currencies.add(currency)
                result.warnings.append(
                    f"rows in {currency} skipped (line {lineno} first): only USD is imported, no FX conversion"
                )
            continue

        raw_id = (row.get(id_col) or "").strip() if id_col else ""
        video = _match_video(videos, raw_id)
        per_channel[day] += amount
        if video is not None:
            per_video[(video.id, day)] += amount
        else:
            unattributed[day] += amount
            if raw_id:
                title = (row.get(title_col) or "").strip() if title_col else ""
                result.warnings.append(
                    f"line {lineno}: id {raw_id!r}{f' ({title})' if title else ''} matches no video on "
                    f"{channel.key}; counted at channel level"
                )

    # ---- write: set (not add), so re-importing the same export is idempotent
    for (video_id, day), amount in per_video.items():
        m = session.scalar(
            select(DailyMetric).where(
                DailyMetric.video_id == video_id, DailyMetric.platform == Platform.FACEBOOK, DailyMetric.day == day
            )
        )
        if m is None:
            m = DailyMetric(video_id=video_id, platform=Platform.FACEBOOK, day=day)
            session.add(m)
        m.estimated_revenue = round(amount, 6)
    for day, amount in per_channel.items():
        cm = session.scalar(
            select(ChannelDailyMetric).where(
                ChannelDailyMetric.channel_id == channel.id,
                ChannelDailyMetric.platform == Platform.FACEBOOK,
                ChannelDailyMetric.day == day,
            )
        )
        if cm is None:
            cm = ChannelDailyMetric(channel_id=channel.id, platform=Platform.FACEBOOK, day=day)
            session.add(cm)
        cm.estimated_revenue = round(amount, 6)

    result.matched_videos = len({vid for vid, _ in per_video})
    result.channel_rows = len(per_channel)
    all_days = [d for _, d in per_video] + list(per_channel)
    audit.record(
        session, actor, "facebook.earnings_imported", "channel", channel.id,
        file=p.name, sha256=hashlib.sha256(raw_bytes).hexdigest(), rows=result.rows,
        matched_videos=result.matched_videos, video_day_rows=len(per_video), channel_rows=result.channel_rows,
        total_usd=round(sum(per_channel.values()), 6), unattributed_usd=round(sum(unattributed.values()), 6),
        skipped=result.skipped, first_day=min(all_days) if all_days else None,
        last_day=max(all_days) if all_days else None, warnings=result.warnings[:50],
    )
    session.flush()
    return result


def _match_video(videos: dict[str, Video], raw_id: str) -> Video | None:
    if not raw_id:
        return None
    raw_id = raw_id.strip().strip("'\"")
    if raw_id.endswith(".0"):  # ids mangled into floats by spreadsheet tools
        raw_id = raw_id[:-2]
    if raw_id in videos:
        return videos[raw_id]
    if "_" in raw_id:  # post ids look like <page_id>_<object_id>
        return videos.get(raw_id.rsplit("_", 1)[1])
    return None
