"""Monthly policy watch: snapshot the YouTube and Meta policy pages and flag changes for the monthly review.

Policies change often (YouTube renamed "repetitious" to "inauthentic content" in July 2025; Meta tightened its
unoriginal-content rules the same month). Once a month the agent fetches each page in :data:`POLICY_PAGES`,
reduces it to normalised text, hashes it and compares the hash with the latest stored
:class:`~ytagent.db.models.PolicySnapshot`. Changed pages are returned (with a short diff) so the human can read
what changed in the monthly review. Nothing is changed automatically: a policy change is a reason for a human to
review the guardrails, never something the agent acts on by itself.

One page failing (network error, 404, redirect to a login wall) never stops the others.
"""

from __future__ import annotations

import difflib
import hashlib
import logging
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path

import httpx
import yaml
from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.db.models import PolicySnapshot, utcnow

log = logging.getLogger(__name__)

__all__ = [
    "POLICY_PAGES",
    "PageResult",
    "PolicyCheckResult",
    "PolicyPage",
    "changed_since",
    "check_policies",
    "content_hash",
    "html_to_text",
    "latest_snapshot",
    "load_policy_pages",
    "render_policy_report",
    "write_policy_report",
]


@dataclass(frozen=True)
class PolicyPage:
    """One policy page to watch. ``name`` is a stable slug used for snapshots; keep it unchanged across edits."""

    name: str
    title: str
    url: str
    platform: str  # "youtube" | "meta"


#: The pages named in the project scope ("Platform rules that shape the design"). Edit freely; URLs move.
#: To override without touching code, put a list of {name, title, url, platform} under ``pages:`` in
#: ``config/policy_pages.yaml`` (see :func:`load_policy_pages`).
POLICY_PAGES: tuple[PolicyPage, ...] = (
    PolicyPage("youtube_monetization_policies", "YouTube channel monetization policies (reused + inauthentic content)",
               "https://support.google.com/youtube/answer/1311392?hl=en", "youtube"),
    PolicyPage("youtube_ypp_overview", "YouTube Partner Program overview and eligibility",
               "https://support.google.com/youtube/answer/72851?hl=en", "youtube"),
    PolicyPage("youtube_copyright", "YouTube copyright and Content ID",
               "https://support.google.com/youtube/answer/2797466?hl=en", "youtube"),
    PolicyPage("youtube_content_id", "How Content ID works",
               "https://support.google.com/youtube/answer/2797370?hl=en", "youtube"),
    PolicyPage("youtube_terms", "YouTube Terms of Service (downloading)", "https://www.youtube.com/t/terms", "youtube"),
    PolicyPage("youtube_altered_synthetic", "YouTube altered or synthetic content disclosure",
               "https://support.google.com/youtube/answer/14328491?hl=en", "youtube"),
    PolicyPage("youtube_made_for_kids", "YouTube Made for Kids (COPPA)",
               "https://support.google.com/youtube/answer/9528076?hl=en", "youtube"),
    PolicyPage("youtube_medical_misinformation", "YouTube medical misinformation policy",
               "https://support.google.com/youtube/answer/13813322?hl=en", "youtube"),
    PolicyPage("youtube_advertiser_friendly", "YouTube advertiser-friendly content guidelines",
               "https://support.google.com/youtube/answer/6162278?hl=en", "youtube"),
    PolicyPage("meta_content_monetization", "Meta content monetization policies",
               "https://www.facebook.com/business/help/1348682518563619", "meta"),
    PolicyPage("meta_partner_monetization", "Meta partner monetization policies",
               "https://www.facebook.com/business/help/169845596919485", "meta"),
    PolicyPage("meta_unoriginal_content", "Meta unoriginal content guidance (Facebook creators)",
               "https://creators.facebook.com/blog/combating-unoriginal-content", "meta"),
)

DEFAULT_TIMEOUT = httpx.Timeout(30.0, connect=15.0)
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
MIN_TEXT_CHARS = 200  # less than this after stripping = probably a consent / login wall, treated as a failure
DIFF_MAX_LINES = 60

_SKIP_TAGS = frozenset({"script", "style", "noscript", "template", "svg", "head", "iframe", "canvas"})
_MAIN_TAGS = frozenset({"main", "article"})
_BLOCK_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "br", "dd", "div", "dl", "dt", "figcaption", "figure",
    "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header", "hr", "li", "main", "nav", "ol", "p",
    "pre", "section", "table", "td", "th", "tr", "ul",
})
_VOID_TAGS = frozenset({"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "embed", "source",
                        "track", "wbr"})


# ---------------------------------------------------------------- HTML -> text
class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.all_parts: list[str] = []
        self.main_parts: list[str] = []
        self._skip = 0
        self._main = 0

    def _emit(self, text: str) -> None:
        self.all_parts.append(text)
        if self._main:
            self.main_parts.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "body":  # tolerate pages that never close <head>
            self._skip = 0
            return
        if tag in _SKIP_TAGS:
            if tag not in _VOID_TAGS:
                self._skip += 1
            return
        if tag in _MAIN_TAGS:
            self._main += 1
        if tag in _BLOCK_TAGS and not self._skip:
            self._emit("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _BLOCK_TAGS and not self._skip:
            self._emit("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
            return
        if tag in _BLOCK_TAGS and not self._skip:
            self._emit("\n")
        if tag in _MAIN_TAGS:
            self._main = max(0, self._main - 1)

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self._emit(data)


def _normalise(text: str) -> str:
    lines = []
    for line in text.replace("\r", "\n").split("\n"):
        line = re.sub(r"\s+", " ", line.replace("\xa0", " ")).strip()
        if line:
            lines.append(line)
    return "\n".join(lines)


def html_to_text(html: str) -> str:
    """Reduce an HTML page to normalised, comparable text.

    Scripts, styles and other non-content elements are dropped; block elements become line breaks; whitespace is
    collapsed and empty lines removed. When the page has a ``<main>``/``<article>`` element with real content, only
    that is kept, so navigation menus and footers (which change often) don't trigger false alarms.
    """
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    main = _normalise("".join(parser.main_parts))
    if len(main) >= MIN_TEXT_CHARS:
        return main
    return _normalise("".join(parser.all_parts))


def content_hash(text: str) -> str:
    """sha256 hex digest of the normalised text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------- configuration
def load_policy_pages(path: Path | None = None) -> list[PolicyPage]:
    """Pages to watch: ``config/policy_pages.yaml`` (``pages:`` list) if it exists, else :data:`POLICY_PAGES`."""
    if path is None:
        from ytagent.config import PROJECT_ROOT

        path = PROJECT_ROOT / "config" / "policy_pages.yaml"
    if not path.exists():
        return list(POLICY_PAGES)
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    pages = []
    for item in raw.get("pages", []):
        try:
            pages.append(PolicyPage(name=str(item["name"]), title=str(item.get("title") or item["name"]),
                                    url=str(item["url"]), platform=str(item.get("platform", ""))))
        except (KeyError, TypeError) as exc:
            raise ValueError(f"{path}: every page needs at least 'name' and 'url' ({item!r})") from exc
    names = [p.name for p in pages]
    if len(names) != len(set(names)):
        raise ValueError(f"{path}: duplicate page names")
    return pages


# ---------------------------------------------------------------- results
@dataclass
class PageResult:
    page: PolicyPage
    status: str  # "new" | "unchanged" | "changed" | "failed"
    content_hash: str | None = None
    previous_hash: str | None = None
    snapshot_id: int | None = None
    snapshot_path: str | None = None
    previous_path: str | None = None
    diff: str = ""  # unified diff against the previous snapshot text (truncated), for changed pages
    error: str | None = None


@dataclass
class PolicyCheckResult:
    checked_at: datetime
    pages: list[PageResult] = field(default_factory=list)

    def _by(self, status: str) -> list[PageResult]:
        return [p for p in self.pages if p.status == status]

    @property
    def changed(self) -> list[PageResult]:
        return self._by("changed")

    @property
    def unchanged(self) -> list[PageResult]:
        return self._by("unchanged")

    @property
    def new(self) -> list[PageResult]:
        return self._by("new")

    @property
    def failed(self) -> list[PageResult]:
        return self._by("failed")


# ---------------------------------------------------------------- fetching
def _fetch(client: httpx.Client, url: str, *, retries: int, backoff: float, sleep: Callable[[float], None]) -> str:
    """GET ``url`` with retries on 429/5xx/transport errors. Raises ``RuntimeError`` on final failure."""
    last = ""
    for attempt in range(retries + 1):
        try:
            resp = client.get(url)
        except httpx.TransportError as exc:
            last = f"{type(exc).__name__}: {exc}"
        else:
            if resp.status_code < 400:
                return resp.text
            if resp.status_code not in RETRY_STATUSES:
                raise RuntimeError(f"HTTP {resp.status_code} for {url}")
            last = f"HTTP {resp.status_code}"
        if attempt < retries:
            delay = min(60.0, backoff * (2**attempt))
            log.info("policy watch: retrying %s after %s (%.1fs)", url, last, delay)
            sleep(delay)
    raise RuntimeError(f"{url} failed after {retries + 1} attempts: {last}")


def latest_snapshot(session: Session, name: str) -> PolicySnapshot | None:
    """Most recent stored snapshot for the page ``name``."""
    return session.scalars(
        select(PolicySnapshot).where(PolicySnapshot.name == name)
        .order_by(PolicySnapshot.fetched_at.desc(), PolicySnapshot.id.desc())
    ).first()


def changed_since(session: Session, since: datetime) -> list[PolicySnapshot]:
    """Snapshots flagged ``changed`` that were taken at or after ``since`` (naive UTC), newest first."""
    return list(session.scalars(
        select(PolicySnapshot).where(PolicySnapshot.changed.is_(True), PolicySnapshot.fetched_at >= since)
        .order_by(PolicySnapshot.fetched_at.desc())
    ).all())


def _read_text(path: str | None) -> str | None:
    if not path:
        return None
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return None


def _diff(old: str | None, new: str, name: str) -> str:
    if old is None:
        return "(previous snapshot text not available)"
    lines = list(difflib.unified_diff(old.splitlines(), new.splitlines(), f"{name} (previous)", f"{name} (now)",
                                      n=1, lineterm=""))
    if len(lines) > DIFF_MAX_LINES:
        lines = lines[:DIFF_MAX_LINES] + [f"... ({len(lines) - DIFF_MAX_LINES} more diff lines)"]
    return "\n".join(lines)


def _save_text(snapshot_dir: Path, page: PolicyPage, text: str, digest: str, now: datetime) -> Path:
    folder = snapshot_dir / page.name
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{now:%Y%m%dT%H%M%SZ}_{digest[:12]}.txt"
    path.write_text(f"# {page.title}\n# {page.url}\n# fetched {now.isoformat()}Z sha256={digest}\n\n{text}\n",
                    encoding="utf-8")
    return path


def _strip_header(saved: str | None) -> str | None:
    if saved is None:
        return None
    parts = saved.split("\n\n", 1)
    return parts[1].rstrip("\n") if len(parts) == 2 and parts[0].startswith("# ") else saved


# ---------------------------------------------------------------- the check
def check_policies(
    session: Session,
    pages: Sequence[PolicyPage] | None = None,
    *,
    client: httpx.Client | None = None,
    snapshot_dir: Path | None = None,
    actor: str = audit.agent("policy_watch"),
    now: datetime | None = None,
    retries: int = 2,
    backoff: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
    user_agent: str | None = None,
) -> PolicyCheckResult:
    """Fetch every policy page, store a :class:`PolicySnapshot` per page and return which pages changed.

    The first snapshot of a page is a baseline (``status="new"``, ``changed=False``). Later snapshots are
    ``changed=True`` when the normalised text hash differs from the latest stored one. Snapshot text is saved under
    ``snapshot_dir`` (default ``settings.data_dir / "policy_snapshots"``) when a page is new or changed; unchanged
    snapshots point at the previous file. Failures are recorded per page and never stop the run.

    The session is flushed, not committed (the caller owns the transaction). An ``policy.checked`` audit entry
    summarises the run.
    """
    from ytagent.config import get_settings

    settings = get_settings()
    pages = list(pages) if pages is not None else load_policy_pages()
    snapshot_dir = Path(snapshot_dir) if snapshot_dir is not None else settings.data_dir / "policy_snapshots"
    now = now or utcnow()
    owns_client = client is None
    if client is None:
        client = httpx.Client(
            headers={"User-Agent": user_agent or settings.http_user_agent,
                     "Accept-Language": "en-US,en;q=0.8"},
            timeout=DEFAULT_TIMEOUT, follow_redirects=True,
        )
    result = PolicyCheckResult(checked_at=now)
    try:
        for page in pages:
            result.pages.append(_check_one(session, client, page, snapshot_dir, now,
                                           retries=retries, backoff=backoff, sleep=sleep))
    finally:
        if owns_client:
            client.close()

    audit.record(
        session, actor, "policy.checked", "policy_pages", None,
        changed=[p.page.name for p in result.changed], new=[p.page.name for p in result.new],
        failed={p.page.name: p.error for p in result.failed}, unchanged=len(result.unchanged),
    )
    session.flush()
    log.info("policy watch: %d changed, %d new, %d unchanged, %d failed", len(result.changed), len(result.new),
             len(result.unchanged), len(result.failed))
    return result


def _check_one(session: Session, client: httpx.Client, page: PolicyPage, snapshot_dir: Path, now: datetime, *,
               retries: int, backoff: float, sleep: Callable[[float], None]) -> PageResult:
    try:
        html = _fetch(client, page.url, retries=retries, backoff=backoff, sleep=sleep)
        text = html_to_text(html)
        if len(text) < MIN_TEXT_CHARS:
            raise RuntimeError(
                f"only {len(text)} characters of text after stripping HTML (consent or login wall?)"
            )
    except Exception as exc:  # noqa: BLE001 - one page never stops the others
        log.warning("policy watch: %s (%s) failed: %s", page.name, page.url, exc)
        return PageResult(page=page, status="failed", error=f"{type(exc).__name__}: {exc}")

    digest = content_hash(text)
    prev = latest_snapshot(session, page.name)
    if prev is None:
        status, changed = "new", False
    elif prev.content_hash == digest:
        status, changed = "unchanged", False
    else:
        status, changed = "changed", True

    diff = ""
    path: str | None
    if status == "unchanged":
        path = prev.snapshot_path if prev else None
    else:
        try:
            path = str(_save_text(snapshot_dir, page, text, digest, now))
        except OSError as exc:
            log.warning("policy watch: could not save snapshot text for %s: %s", page.name, exc)
            path = None
        if status == "changed":
            diff = _diff(_strip_header(_read_text(prev.snapshot_path if prev else None)), text, page.name)

    snap = PolicySnapshot(name=page.name, url=page.url, content_hash=digest, changed=changed, snapshot_path=path,
                          fetched_at=now)
    session.add(snap)
    session.flush()
    return PageResult(page=page, status=status, content_hash=digest, previous_hash=prev.content_hash if prev else None,
                      snapshot_id=snap.id, snapshot_path=path, previous_path=prev.snapshot_path if prev else None,
                      diff=diff)


# ---------------------------------------------------------------- report
def render_policy_report(result: PolicyCheckResult) -> str:
    """Markdown summary for the monthly review: changed pages first (with diffs), then failures and baselines."""
    out = [f"# Policy check {result.checked_at:%Y-%m-%d}", ""]
    if result.changed:
        out += ["## Changed since the last check - read these before the next upload", ""]
        for p in result.changed:
            out += [f"### {p.page.title}", "", f"- URL: {p.page.url}", f"- Snapshot: {p.snapshot_path or 'n/a'}",
                    f"- Previous: {p.previous_path or 'n/a'}", "", "```diff", p.diff or "(no diff)", "```", ""]
        out += ["A policy change can affect the guardrails (caps, disclosure, kids, health, reused content). "
                "Review them by hand; the agent never relaxes a guardrail on its own.", ""]
    else:
        out += ["No watched policy page changed since the last check.", ""]
    if result.failed:
        out += ["## Could not check", ""]
        out += [f"- {p.page.title} ({p.page.url}): {p.error}" for p in result.failed]
        out += ["", "Check these pages by hand, and fix the URL in POLICY_PAGES / config/policy_pages.yaml if it "
                "moved.", ""]
    if result.new:
        out += ["## First snapshot (baseline)", ""]
        out += [f"- {p.page.title} ({p.page.url})" for p in result.new]
        out.append("")
    if result.unchanged:
        out += ["## Unchanged", ""]
        out += [f"- {p.page.title}" for p in result.unchanged]
        out.append("")
    return "\n".join(out)


def write_policy_report(result: PolicyCheckResult, path: Path | None = None) -> Path:
    """Write :func:`render_policy_report` to ``path`` (default ``data/reports/policy_check_YYYY-MM-DD.md``)."""
    if path is None:
        from ytagent.config import get_settings

        path = get_settings().data_dir / "reports" / f"policy_check_{result.checked_at:%Y-%m-%d}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_policy_report(result), encoding="utf-8")
    return path


def pages_by_platform(pages: Iterable[PolicyPage], platform: str) -> list[PolicyPage]:
    """Filter helper (``"youtube"`` or ``"meta"``)."""
    return [p for p in pages if p.platform == platform]
