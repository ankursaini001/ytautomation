"""Approval queue dashboard (Module 6): the one place a human lets a video go public.

A small FastAPI + Jinja2 app, bound to localhost by default. It lists what needs a human (review, health
sign-off, copyright confirmation, upload/export, manual steps) and gives one-tap actions. Every action is
taken as ``audit.human(settings.approver_name)`` and goes through the state machine and guardrails; errors come
back as flash messages instead of 500s.

Security:
  * binds 127.0.0.1 unless configured otherwise; :func:`serve` refuses a non-loopback bind without a token
  * if ``YTAGENT_DASHBOARD_TOKEN`` is set, every request needs it: ``?token=`` once sets an httponly cookie, and
    every POST form carries it as a hidden field (checked with ``hmac.compare_digest``), which also blocks CSRF
  * without a token (the loopback default) every POST form still carries a random per-process CSRF token, and the
    ``Host`` header must be a loopback / configured name, so a DNS-rebinding page can neither read the token
    nor post as the human
  * POSTs from another origin, an opaque origin (``Origin: null``: sandboxed iframes, data: URLs) or a
    cross-site fetch are refused; pages can't be framed (one-tap actions + clickjacking don't mix)
  * media/thumbnail routes serve only files registered on a Video row, looked up by id - never a client path

``/batch`` reviews a day's code-made (Module 8) videos at once: each card plays the video and shows its hook, the
simulated outcome, QA findings and compliance values; "Approve selected" records one human decision per video.
"""

from __future__ import annotations

import hmac
import ipaddress
import json
import logging
import mimetypes
import os
import re
import secrets
from collections.abc import Callable, Iterator
from datetime import date, datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote, urlencode, urlsplit
from zoneinfo import ZoneInfo

from fastapi import FastAPI, Form, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.orm import Session, sessionmaker
from starlette.concurrency import run_in_threadpool

from ytagent import audit
from ytagent.config import Settings
from ytagent.db.models import (
    AuditLog,
    DecisionType,
    Platform,
    ProductionItem,
    Video,
    VideoFormat,
    VideoStatus,
)
from ytagent.db.usage import rollback_preserving_usage
from ytagent.guardrails import (
    GuardrailViolation,
    ProtectedSettingError,
    assert_actor_may_modify,
    check_content,
    check_publishable,
)
from ytagent.pipeline import states
from ytagent.publishing.checklists import studio_checklist
from ytagent.publishing.manual_export import (
    export_manual_package,
    record_manual_schedule,
    record_manual_upload,
)
from ytagent.publishing.publisher import Publisher, PublishError
from ytagent.publishing.scheduling import (
    NoSlotAvailable,
    channel_publish_slots,
    local_to_utc,
    next_publish_slot,
    utc_to_local,
)

log = logging.getLogger(__name__)

__all__ = ["TOKEN_COOKIE", "TOKEN_ENV", "check_bind_allowed", "create_app", "serve"]

TEMPLATES_DIR = Path(__file__).with_name("templates")
TOKEN_ENV = "YTAGENT_DASHBOARD_TOKEN"
TOKEN_COOKIE = "ytagent_token"
FLASH_COOKIE = "ytagent_flash"
CHUNK = 256 * 1024
EDITABLE_FLAG_STATES = (VideoStatus.DRAFT, VideoStatus.READY_FOR_REVIEW, VideoStatus.CHANGES_REQUESTED)
USER_ERRORS: tuple[type[BaseException], ...] = (
    GuardrailViolation,
    states.InvalidTransition,
    ProtectedSettingError,
    PublishError,
    NoSlotAvailable,
    ValueError,
    FileExistsError,
)

PublisherFactory = Callable[[Session], Publisher]


# ---------------------------------------------------------------- helpers
def _is_loopback(host: str) -> bool:
    if host in ("localhost", ""):
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def _host_name(host_header: str) -> str:
    """Hostname part of a ``Host`` header (``[::1]:8765`` -> ``::1``, ``localhost:80`` -> ``localhost``)."""
    h = (host_header or "").strip().lower()
    if h.startswith("["):
        return h[1:h.find("]")] if "]" in h else h[1:]
    return h.rsplit(":", 1)[0] if h.count(":") == 1 else h


def check_bind_allowed(host: str, token: str | None) -> None:
    """Refuse to expose the dashboard beyond localhost without an access token."""
    if not _is_loopback(host) and not token:
        raise RuntimeError(
            f"refusing to bind the approval dashboard to {host!r} without {TOKEN_ENV}; "
            "set a long random token or bind to 127.0.0.1"
        )


def _is_health(v: Video) -> bool:
    return bool(v.is_health or v.channel.health_niche)


def _fmt_violations(gv: GuardrailViolation) -> str:
    return "Blocked by guardrails: " + "; ".join(v.message for v in gv.violations)


def _iter_file(path: Path, start: int, length: int) -> Iterator[bytes]:
    with path.open("rb") as fh:
        fh.seek(start)
        remaining = length
        while remaining > 0:
            chunk = fh.read(min(CHUNK, remaining))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk


_RANGE_RE = re.compile(r"bytes=(\d*)-(\d*)")


def file_response(path: Path, range_header: str | None) -> Response:
    """Stream ``path`` with single-range (RFC 7233) support so HTML5 players can seek."""
    size = path.stat().st_size
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    headers = {"Accept-Ranges": "bytes", "Cache-Control": "private, max-age=60"}
    m = _RANGE_RE.fullmatch((range_header or "").strip())
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            start = int(m.group(1))
            end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
        else:  # suffix range: last N bytes
            start, end = max(0, size - int(m.group(2))), size - 1
        if start >= size or start > end:
            return Response(status_code=416, headers={**headers, "Content-Range": f"bytes */{size}"})
        length = end - start + 1
        headers.update({"Content-Range": f"bytes {start}-{end}/{size}", "Content-Length": str(length)})
        return StreamingResponse(_iter_file(path, start, length), status_code=206, media_type=ctype,
                                 headers=headers)
    headers["Content-Length"] = str(size)
    return StreamingResponse(_iter_file(path, 0, size), media_type=ctype, headers=headers)


def _srt_to_vtt(text: str) -> str:
    body = re.sub(r"(\d{2}:\d{2}:\d{2}),(\d{3})", r"\1.\2", text.replace("\r\n", "\n").lstrip("﻿"))
    return "WEBVTT\n\n" + body


def _parse_yes_no(value: str, field: str) -> bool | None:
    v = (value or "").strip().lower()
    if v == "":
        return None
    if v in ("yes", "no"):
        return v == "yes"
    raise ValueError(f"{field} must be exactly 'yes' or 'no'")


def _safe_href(url: str | None) -> str:
    """Only http(s) links are rendered as links (no javascript:/data: URLs from scraped sources)."""
    u = (url or "").strip()
    return u if urlsplit(u).scheme in ("http", "https") else "#"


def _safe_back(back: str | None) -> str | None:
    """A local ``/batch`` URL to return to after an action, or None (never an open redirect)."""
    b = (back or "").strip()
    if b == "/batch" or (b.startswith("/batch?") and "//" not in b and "\\" not in b):
        return b
    return None


def _outcome_text(outcome: dict[str, Any]) -> str:
    """What happened on screen, for the reviewer: the answer text, else the winner colour / count."""
    if not outcome:
        return ""
    if outcome.get("answer_text"):
        return str(outcome["answer_text"])
    parts = []
    if outcome.get("winner_color"):
        parts.append(f"winner: {outcome['winner_color']}")
    if outcome.get("final_count") is not None:
        parts.append(f"count: {outcome['final_count']}")
    return ", ".join(parts)


def _production_card(v: Video) -> dict[str, Any]:
    """Everything the batch page shows for one production video."""
    item = v.production
    spec = item.scene_spec or {}
    palette = spec.get("palette") or {}
    qa = item.qa or {}
    return {
        "v": v, "item": item,
        "titles": list(dict.fromkeys([t for t in [v.title, *(v.title_options or [])] if t])),
        "hook": (spec.get("hook") or {}).get("question", ""),
        "outcome": _outcome_text(item.outcome or {}),
        "palette": palette.get("name", ""),
        "swatches": [c for c in (palette.get("colors") or [])[:8] if re.fullmatch(r"#[0-9A-Fa-f]{6}", str(c))],
        "duration": spec.get("duration_s") or v.duration_s,
        "findings": qa.get("findings", []),
        "violations": check_content(v),
        "chapters": [(int(t), str(label)) for t, label in (item.chapters or [])],
        "has_thumb": bool(v.thumbnail_paths and Path(v.thumbnail_paths[0]).is_file()),
        "has_keyframe": _poster_path(v) is not None,
        "media_ok": bool(v.file_path and Path(v.file_path).is_file()),
    }


def _poster_path(v: Video) -> Path | None:
    """A middle keyframe of a production render (registered on its ProductionItem), for the video poster."""
    item = v.production
    frames = [Path(p) for p in ((item.stats or {}).get("keyframes") or [])] if item is not None else []
    frames = [p for p in frames if p.suffix.lower() == ".png" and p.is_file()]
    return frames[len(frames) // 2] if frames else None


def _local_input_value(dt_utc: datetime | None, tz: str) -> str:
    if dt_utc is None:
        return ""
    return utc_to_local(dt_utc, tz).strftime("%Y-%m-%dT%H:%M")


# ---------------------------------------------------------------- app factory
def create_app(
    session_factory: sessionmaker[Session] | Callable[[], Session],
    settings: Settings,
    publisher_factory: PublisherFactory | None = None,
    *,
    dashboard_token: str | None = None,
    allowed_hosts: list[str] | None = None,
) -> FastAPI:
    """Build the approval dashboard.

    Args:
        session_factory: callable returning a new SQLAlchemy Session (e.g. ``make_session_factory()``).
        settings: runtime settings (``approver_name``, ``youtube_api_audited``, ``data_dir``, ``channels_file``).
        publisher_factory: optional ``session -> Publisher``; enables the Upload / Schedule buttons.
        dashboard_token: access token; defaults to ``$YTAGENT_DASHBOARD_TOKEN``. Empty/None disables token auth
            (POST forms are then protected by a random per-process CSRF token instead).
        allowed_hosts: host names accepted in the ``Host`` header when no access token is set (DNS-rebinding
            defence). Defaults to 127.0.0.1, localhost, ::1 and ``settings.dashboard_host``.
    """
    token = dashboard_token if dashboard_token is not None else (
        getattr(settings, "dashboard_token", None) or os.environ.get(TOKEN_ENV) or None
    )
    # Every POST form carries this secret: the access token when set, else a random per-process CSRF token.
    form_secret = token or secrets.token_urlsafe(32)
    hosts = {h.strip().lower().strip("[]") for h in (allowed_hosts or []) if h and h.strip()}
    if allowed_hosts is None:
        hosts = {"127.0.0.1", "localhost", "::1"}
        configured = str(getattr(settings, "dashboard_host", "") or "").strip().lower().strip("[]")
        if configured and configured not in ("0.0.0.0", "::"):
            hosts.add(configured)
    actor = audit.human(settings.approver_name)
    templates = Jinja2Templates(directory=str(TEMPLATES_DIR))
    templates.env.globals.update(
        fmt_local=lambda dt, tz: "" if dt is None else utc_to_local(dt, tz).strftime("%a %d %b %Y %H:%M %Z"),
        fmt_utc=lambda dt: "" if dt is None else f"{dt:%Y-%m-%d %H:%M} UTC",
        safe_href=_safe_href,
    )

    app = FastAPI(title="ytagent approval queue", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.settings = settings
    app.state.token_required = bool(token)
    app.state.form_token = form_secret

    # ------------------------------------------------------------ auth + headers
    def _token_ok(candidate: str | None) -> bool:
        return bool(token) and bool(candidate) and hmac.compare_digest(str(candidate).encode(), token.encode())

    @app.middleware("http")
    async def security(request: Request, call_next):
        if not token and _host_name(request.headers.get("host", "")) not in hosts:
            # A DNS-rebinding page reaches 127.0.0.1 under its own host name; never serve it (it could read the
            # CSRF token from a page and post as the human).
            return PlainTextResponse("unexpected Host header", status_code=421)
        if token:
            q = request.query_params.get("token")
            if q is not None and request.method == "GET":
                if not _token_ok(q):
                    return PlainTextResponse("invalid token", status_code=401)
                rest = [(k, v) for k, v in request.query_params.multi_items() if k != "token"]
                target = request.url.path + (f"?{urlencode(rest)}" if rest else "")
                resp = RedirectResponse(target, status_code=303)
                resp.set_cookie(TOKEN_COOKIE, token, httponly=True, samesite="strict", max_age=30 * 86400)
                return resp
            if not _token_ok(request.cookies.get(TOKEN_COOKIE)) and request.method != "POST":
                return PlainTextResponse(
                    "Access token required: open the dashboard once with ?token=<YTAGENT_DASHBOARD_TOKEN>.",
                    status_code=401,
                )
        if request.method == "POST":
            origin = request.headers.get("origin")
            if origin is not None and (origin.strip().lower() == "null"
                                       or urlsplit(origin).netloc != request.headers.get("host", "")):
                return PlainTextResponse("cross-origin request refused", status_code=403)
            if request.headers.get("sec-fetch-site", "").lower() in ("cross-site", "same-site"):
                return PlainTextResponse("cross-site request refused", status_code=403)
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; media-src 'self'; "
            "frame-ancestors 'none'; form-action 'self'",
        )
        return response

    def _check_post(form_token: str) -> None:
        """POSTs need the form secret in the body (not just a cookie): this is the CSRF defence. It is the access
        token when one is set, else the per-process CSRF token rendered into every form."""
        if not form_token or not hmac.compare_digest(str(form_token).encode(), form_secret.encode()):
            raise HTTPException(status_code=403, detail="missing or invalid form token (reload the page)")

    # ------------------------------------------------------------ flash + rendering
    def _redirect(url: str, msg: str | None = None, level: str = "info") -> RedirectResponse:
        resp = RedirectResponse(url, status_code=303)
        if msg:
            resp.set_cookie(FLASH_COOKIE, quote(json.dumps([level, msg[:1500]])), httponly=True, samesite="strict")
        return resp

    def _pop_flash(request: Request) -> tuple[str, str] | None:
        raw = request.cookies.get(FLASH_COOKIE)
        if not raw:
            return None
        try:
            level, msg = json.loads(unquote(raw))
            return (str(level) if level in ("info", "success", "warning", "error") else "info", str(msg))
        except (ValueError, TypeError):
            return None

    def _render(request: Request, name: str, ctx: dict[str, Any]) -> HTMLResponse:
        flash = _pop_flash(request)
        ctx = {"flash": flash, "token": form_secret, "approver": actor, "settings": settings, **ctx}
        resp = templates.TemplateResponse(request, name, ctx)
        if flash:
            resp.delete_cookie(FLASH_COOKIE)
        return resp

    def _get_video(s: Session, video_id: int) -> Video:
        v = s.get(Video, video_id)
        if v is None:
            raise HTTPException(status_code=404, detail="video not found")
        return v

    def _act(video_id: int, form_token: str, fn: Callable[[Session, Video], str | tuple[str, str] | None],
             back: str | None = None) -> RedirectResponse:
        """Run one human action in its own transaction; user-facing errors become flash messages."""
        _check_post(form_token)
        url = back or f"/video/{video_id}"
        with session_factory() as s:
            v = _get_video(s, video_id)
            try:
                out = fn(s, v)
                s.commit()
            except GuardrailViolation as gv:
                rollback_preserving_usage(s)
                return _redirect(url, _fmt_violations(gv), "error")
            except USER_ERRORS as exc:
                rollback_preserving_usage(s)
                return _redirect(url, str(exc), "error")
            except Exception as exc:  # noqa: BLE001 - never a 500 for a one-tap action
                log.exception("dashboard action failed for video %s", video_id)
                rollback_preserving_usage(s)
                return _redirect(url, f"Action failed: {type(exc).__name__}: {exc}", "error")
        if isinstance(out, tuple):
            level, msg = out
            return _redirect(url, msg, level)
        return _redirect(url, out or "Done.", "success")

    # ------------------------------------------------------------ pages
    @app.get("/healthz", response_class=PlainTextResponse)
    def healthz() -> str:
        return "ok"

    @app.get("/", response_class=HTMLResponse)
    def queue(request: Request) -> HTMLResponse:
        with session_factory() as s:
            vids = s.execute(
                select(Video).where(Video.status.in_([
                    VideoStatus.DRAFT, VideoStatus.CHANGES_REQUESTED, VideoStatus.READY_FOR_REVIEW,
                    VideoStatus.APPROVED, VideoStatus.FAILED, VideoStatus.MANUAL_EXPORTED,
                    VideoStatus.UPLOADED_PRIVATE, VideoStatus.SCHEDULED,
                ])).order_by(Video.created_at, Video.id)
            ).scalars().all()
            sections: list[tuple[str, str, list[Video]]] = [
                ("review", "Ready for review", [v for v in vids if v.status == VideoStatus.READY_FOR_REVIEW]),
                ("health", "Health videos awaiting reviewer sign-off", [
                    v for v in vids if _is_health(v) and not v.reviewer_signoff_by and v.status in (
                        VideoStatus.DRAFT, VideoStatus.CHANGES_REQUESTED, VideoStatus.READY_FOR_REVIEW)
                ]),
                ("copyright", "Uploaded privately: confirm YouTube's copyright check", [
                    v for v in vids if v.status == VideoStatus.UPLOADED_PRIVATE and v.copyright_check_passed is None
                ]),
                ("copyright_failed", "Copyright check failed: reject or request changes", [
                    v for v in vids if v.status == VideoStatus.UPLOADED_PRIVATE and v.copyright_check_passed is False
                ]),
                ("schedule", "Copyright check passed: ready to schedule", [
                    v for v in vids if v.status == VideoStatus.UPLOADED_PRIVATE and v.copyright_check_passed is True
                ]),
                ("approved", "Approved: upload or export", [
                    v for v in vids if v.status in (VideoStatus.APPROVED, VideoStatus.FAILED)
                ]),
                ("manual", "Exported: waiting for the manual upload", [
                    v for v in vids if v.status == VideoStatus.MANUAL_EXPORTED
                ]),
                ("scheduled", "Scheduled", [v for v in vids if v.status == VideoStatus.SCHEDULED]),
            ]
            batch_pending = s.scalar(
                select(func.count(Video.id)).join(ProductionItem, ProductionItem.video_id == Video.id)
                .where(Video.status == VideoStatus.READY_FOR_REVIEW)
            ) or 0
            return _render(request, "queue.html", {"sections": sections, "batch_pending": batch_pending,
                                                   "total": sum(len(x[2]) for x in sections[:-1])})

    @app.get("/video/{video_id}", response_class=HTMLResponse)
    def video_detail(request: Request, video_id: int) -> HTMLResponse:
        with session_factory() as s:
            v = _get_video(s, video_id)
            ch = v.channel
            platforms = [Platform.YOUTUBE] + ([Platform.FACEBOOK] if ch.facebook_page_id else [])
            content_violations = check_content(v)
            needs_copyright = v.status not in (VideoStatus.READY_FOR_REVIEW, VideoStatus.APPROVED,
                                               VideoStatus.MANUAL_EXPORTED, VideoStatus.DRAFT,
                                               VideoStatus.CHANGES_REQUESTED)
            gate = {p.value: check_publishable(s, v, p, None, require_copyright_check=needs_copyright)
                    for p in platforms}
            title_options = list(dict.fromkeys([t for t in [v.title, *(v.title_options or [])] if t]))
            thumbs = [(i, Path(t).name, Path(t).is_file()) for i, t in enumerate(v.thumbnail_paths or [])]
            chosen_idx = 0
            if v.chosen_thumbnail and v.chosen_thumbnail in (v.thumbnail_paths or []):
                chosen_idx = v.thumbnail_paths.index(v.chosen_thumbnail)
            suggested = None
            if v.status in (VideoStatus.UPLOADED_PRIVATE, VideoStatus.APPROVED, VideoStatus.MANUAL_EXPORTED):
                try:
                    suggested = next_publish_slot(s, v, platforms, channel_publish_slots(ch, settings.channels_file))
                except (NoSlotAvailable, ValueError):
                    suggested = None
            parent = s.get(Video, v.parent_video_id) if v.parent_video_id else None
            history = s.execute(
                select(AuditLog).where(AuditLog.entity == "video", AuditLog.entity_id == str(v.id))
                .order_by(AuditLog.at.desc(), AuditLog.id.desc()).limit(30)
            ).scalars().all()
            yt_job = next((j for j in v.publish_jobs if j.platform == Platform.YOUTUBE), None)
            ctx = {
                "v": v, "ch": ch, "S": VideoStatus,
                "content_violations": content_violations, "gate": gate, "needs_copyright": needs_copyright,
                "title_options": title_options, "thumbs": thumbs, "chosen_idx": chosen_idx,
                "is_health": _is_health(v),
                "media_ok": bool(v.file_path and Path(v.file_path).is_file()),
                "captions_ok": bool(v.caption_path and Path(v.caption_path).is_file()),
                "flags_editable": v.status in EDITABLE_FLAG_STATES,
                "can_submit": v.status in (VideoStatus.DRAFT, VideoStatus.CHANGES_REQUESTED),
                "can_decide": v.status in (VideoStatus.READY_FOR_REVIEW, VideoStatus.APPROVED,
                                           VideoStatus.UPLOADED_PRIVATE),
                "can_upload": v.status in (VideoStatus.APPROVED, VideoStatus.FAILED) and not v.youtube_video_id,
                "upload_enabled": bool(settings.youtube_api_audited and publisher_factory),
                "can_export": v.status in (VideoStatus.APPROVED, VideoStatus.MANUAL_EXPORTED),
                "can_schedule_api": bool(publisher_factory) and v.status == VideoStatus.UPLOADED_PRIVATE
                and v.copyright_check_passed is True and not (yt_job and yt_job.manual),
                "can_schedule_manual": (v.status == VideoStatus.UPLOADED_PRIVATE and v.copyright_check_passed is True
                                        and bool(yt_job and yt_job.manual))
                or (v.status == VideoStatus.SCHEDULED and bool(yt_job and yt_job.manual)),
                "suggested": suggested,
                "suggested_input": _local_input_value(suggested or v.scheduled_publish_at, ch.timezone),
                "studio": studio_checklist(v, parent) if v.youtube_video_id else None,
                "parent": parent, "history": history, "platforms": platforms,
            }
            return _render(request, "video.html", ctx)

    # ------------------------------------------------------------ batch review (Module 8 production videos)
    def _pending_production(s: Session, channel: str | None) -> list[Video]:
        q = (select(Video).join(ProductionItem, ProductionItem.video_id == Video.id)
             .where(Video.status == VideoStatus.READY_FOR_REVIEW)
             .order_by(ProductionItem.plan_date, ProductionItem.slot_index, Video.id))
        return [v for v in s.scalars(q).all() if not channel or v.channel.key == channel]

    @app.get("/batch", response_class=HTMLResponse)
    def batch(request: Request, day: str = "", channel: str = "") -> HTMLResponse:
        try:
            wanted = date.fromisoformat(day) if day else None
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="day must be YYYY-MM-DD") from exc
        with session_factory() as s:
            pending = _pending_production(s, channel or None)
            shorts = [v for v in pending if v.format == VideoFormat.SHORT]
            days: dict[date, int] = {}
            for v in shorts:
                days[v.production.plan_date] = days.get(v.production.plan_date, 0) + 1
            if wanted is None and days:
                wanted = min(days)
            query = urlencode([(k, x) for k, x in (("day", wanted.isoformat() if wanted else ""),
                                                   ("channel", channel)) if x])
            return _render(request, "batch.html", {
                "cards": [_production_card(v) for v in shorts if v.production.plan_date == wanted],
                "compilations": [_production_card(v) for v in pending if v.format == VideoFormat.LONG],
                "day": wanted, "days": sorted(days.items()), "channel": channel,
                "channels": sorted({v.channel.key for v in pending}),
                "back": "/batch" + (f"?{query}" if query else ""),
            })

    def _approve_many(ids: list[int], titles: dict[int, str]) -> tuple[list[int], list[tuple[int, str]]]:
        """One human decision per video, each in its own transaction (one failure never blocks the rest)."""
        approved: list[int] = []
        failed: list[tuple[int, str]] = []
        for vid in ids:
            with session_factory() as s:
                try:
                    v = s.get(Video, vid)
                    if v is None or v.production is None:
                        raise ValueError("not a production video")
                    if v.status != VideoStatus.READY_FOR_REVIEW:
                        raise states.InvalidTransition(f"it is {v.status.value}, not ready for review")
                    title = titles.get(vid) or v.title
                    if title not in [v.title, *(v.title_options or [])]:
                        raise ValueError("the chosen title is not one of the video's options")
                    thumb = v.chosen_thumbnail or (v.thumbnail_paths[0] if v.thumbnail_paths else None)
                    states.record_decision(s, v, DecisionType.APPROVED, actor, chosen_title=title,
                                           chosen_thumbnail=thumb, comment="approved in batch review")
                    problems = check_content(v)
                    if problems:
                        raise GuardrailViolation(problems)
                    s.commit()
                    approved.append(vid)
                except GuardrailViolation as gv:
                    rollback_preserving_usage(s)
                    failed.append((vid, "; ".join(x.message for x in gv.violations)))
                except USER_ERRORS as exc:
                    rollback_preserving_usage(s)
                    failed.append((vid, str(exc)))
                except Exception as exc:  # noqa: BLE001 - reported per video, never a 500
                    log.exception("batch approval failed for video %s", vid)
                    rollback_preserving_usage(s)
                    failed.append((vid, f"{type(exc).__name__}: {exc}"))
        return approved, failed

    @app.post("/batch/approve")
    async def batch_approve(request: Request) -> RedirectResponse:
        form = await request.form()
        _check_post(str(form.get("token", "")))
        back = _safe_back(str(form.get("back", ""))) or "/batch"
        only = str(form.get("only", "")).strip()
        raw_ids = [only] if only else [str(x) for x in form.getlist("video_id")]
        try:
            ids = list(dict.fromkeys(int(x) for x in raw_ids))
        except ValueError:
            return _redirect(back, "Bad video id in the form.", "error")
        if not ids:
            return _redirect(back, "Select at least one video to approve.", "warning")
        titles = {i: str(form.get(f"title_{i}", "")).strip() for i in ids}
        approved, failed = await run_in_threadpool(_approve_many, ids, titles)
        msg = f"Approved {len(approved)} video(s)" + (": " + ", ".join(f"#{i}" for i in approved) if approved else "")
        msg += "."
        if failed:
            msg += " Not approved: " + "; ".join(f"#{i}: {why}" for i, why in failed)
        return _redirect(back, msg, "success" if not failed else ("warning" if approved else "error"))

    # ------------------------------------------------------------ files (registered paths only)
    @app.get("/media/{video_id}")
    def media(request: Request, video_id: int) -> Response:
        with session_factory() as s:
            v = _get_video(s, video_id)
            path = Path(v.file_path) if v.file_path else None
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="media file not found")
        return file_response(path, request.headers.get("range"))

    @app.get("/keyframe/{video_id}")
    def keyframe(request: Request, video_id: int) -> Response:
        with session_factory() as s:
            path = _poster_path(_get_video(s, video_id))
        if path is None:
            raise HTTPException(status_code=404, detail="keyframe not found")
        return file_response(path, request.headers.get("range"))

    @app.get("/thumb/{video_id}/{idx}")
    def thumb(request: Request, video_id: int, idx: int) -> Response:
        with session_factory() as s:
            v = _get_video(s, video_id)
            paths = list(v.thumbnail_paths or [])
        if not (0 <= idx < len(paths)) or not Path(paths[idx]).is_file():
            raise HTTPException(status_code=404, detail="thumbnail not found")
        return file_response(Path(paths[idx]), request.headers.get("range"))

    @app.get("/captions/{video_id}.vtt")
    def captions(video_id: int) -> Response:
        with session_factory() as s:
            v = _get_video(s, video_id)
            path = Path(v.caption_path) if v.caption_path else None
        if path is None or not path.is_file():
            raise HTTPException(status_code=404, detail="captions not found")
        text = path.read_text(encoding="utf-8", errors="replace")
        if path.suffix.lower() == ".srt":
            text = _srt_to_vtt(text)
        return Response(text, media_type="text/vtt; charset=utf-8")

    # ------------------------------------------------------------ actions
    @app.post("/video/{video_id}/approve")
    def approve(video_id: int, token_: str = Form("", alias="token"), title: str = Form(""),
                custom_title: str = Form(""), thumbnail: str = Form(""), comment: str = Form(""),
                back: str = Form("")):
        def fn(s: Session, v: Video) -> str:
            if v.status != VideoStatus.READY_FOR_REVIEW:
                raise states.InvalidTransition(f"video is {v.status.value}; only videos ready for review are approved")
            chosen_title = (custom_title or title or v.title).strip()
            chosen_thumb = None
            if v.thumbnail_paths:
                idx = int(thumbnail) if thumbnail.strip() else 0
                if not 0 <= idx < len(v.thumbnail_paths):
                    raise ValueError("unknown thumbnail variant")
                chosen_thumb = v.thumbnail_paths[idx]
            states.record_decision(s, v, DecisionType.APPROVED, actor, chosen_title=chosen_title,
                                   chosen_thumbnail=chosen_thumb, comment=comment.strip())
            problems = check_content(v)  # the chosen title must still pass (length, characters ...)
            if problems:
                raise GuardrailViolation(problems)
            return f"Approved with title \"{v.title}\"."
        return _act(video_id, token_, fn, back=_safe_back(back))

    @app.post("/video/{video_id}/reject")
    def reject(video_id: int, token_: str = Form("", alias="token"), comment: str = Form(""),
               back: str = Form("")):
        def fn(s: Session, v: Video) -> str:
            states.record_decision(s, v, DecisionType.REJECTED, actor, comment=comment.strip())
            return f"Rejected #{v.id}."
        return _act(video_id, token_, fn, back=_safe_back(back))

    @app.post("/video/{video_id}/request-changes")
    def request_changes(video_id: int, token_: str = Form("", alias="token"), comment: str = Form(""),
                        back: str = Form("")):
        def fn(s: Session, v: Video) -> str:
            if not comment.strip():
                raise ValueError("say what needs to change")
            states.record_decision(s, v, DecisionType.CHANGES_REQUESTED, actor, comment=comment.strip())
            return f"Changes requested for #{v.id}."
        return _act(video_id, token_, fn, back=_safe_back(back))

    @app.post("/video/{video_id}/flags")
    def set_flags(video_id: int, token_: str = Form("", alias="token"), made_for_kids: str = Form(""),
                  contains_synthetic_media: str = Form("")):
        def fn(s: Session, v: Video) -> str:
            if v.status not in EDITABLE_FLAG_STATES:
                raise states.InvalidTransition(
                    f"video is {v.status.value}; request changes first to edit Made for Kids / disclosure")
            mfk = _parse_yes_no(made_for_kids, "Made for Kids")
            syn = _parse_yes_no(contains_synthetic_media, "Altered or synthetic content")
            if mfk is None and syn is None:
                raise ValueError("choose yes or no")
            changes: dict[str, Any] = {}
            if mfk is not None:
                assert_actor_may_modify(actor, "made_for_kids")
                changes["made_for_kids"] = {"old": v.made_for_kids, "new": mfk}
                v.made_for_kids = mfk
            if syn is not None:
                assert_actor_may_modify(actor, "contains_synthetic_media")
                changes["contains_synthetic_media"] = {"old": v.contains_synthetic_media, "new": syn}
                v.contains_synthetic_media = syn
            audit.record(s, actor, "video.compliance_flags", "video", v.id, protected=True, **changes)
            return "Compliance flags saved."
        return _act(video_id, token_, fn)

    @app.post("/video/{video_id}/submit-review")
    def submit_review(video_id: int, token_: str = Form("", alias="token")):
        def fn(s: Session, v: Video) -> str:
            states.transition(s, v, VideoStatus.READY_FOR_REVIEW, actor, reason="sent to review from dashboard")
            return "Moved to the review queue."
        return _act(video_id, token_, fn)

    @app.post("/video/{video_id}/copyright")
    def copyright_check(video_id: int, token_: str = Form("", alias="token"), result: str = Form(""),
                        note: str = Form("")):
        def fn(s: Session, v: Video) -> tuple[str, str]:
            if result not in ("pass", "fail"):
                raise ValueError("copyright result must be 'pass' or 'fail'")
            assert_actor_may_modify(actor, "copyright_check_passed")
            states.confirm_copyright_check(s, v, actor, passed=result == "pass", note=note.strip())
            if result == "pass":
                return ("success", "Copyright check recorded as passed. The video can be scheduled.")
            return ("warning", "Copyright check recorded as FAILED. Reject the video or request changes.")
        return _act(video_id, token_, fn)

    @app.post("/video/{video_id}/signoff")
    def signoff(video_id: int, token_: str = Form("", alias="token"), note: str = Form("")):
        def fn(s: Session, v: Video) -> str:
            if not _is_health(v):
                raise ValueError("reviewer sign-off applies to health videos only")
            assert_actor_may_modify(actor, "reviewer_signoff_by")
            states.reviewer_signoff(s, v, actor, note=note.strip())
            return "Reviewer sign-off recorded."
        return _act(video_id, token_, fn)

    @app.post("/video/{video_id}/upload")
    def upload(video_id: int, token_: str = Form("", alias="token")):
        def fn(s: Session, v: Video) -> str:
            if publisher_factory is None:
                raise PublishError("no publisher connected; use 'Export for manual upload'")
            res = publisher_factory(s).upload_private(v)
            return f"Uploaded privately as {res.platform_video_id}. Confirm the copyright check once Studio shows it."
        return _act(video_id, token_, fn)

    @app.post("/video/{video_id}/schedule")
    def schedule(video_id: int, token_: str = Form("", alias="token"), publish_at_local: str = Form("")):
        def fn(s: Session, v: Video) -> tuple[str, str]:
            if publisher_factory is None:
                raise PublishError("no publisher connected")
            when = None
            if publish_at_local.strip():
                when = local_to_utc(datetime.fromisoformat(publish_at_local.strip()), ZoneInfo(v.channel.timezone))
            res = publisher_factory(s).schedule(v, publish_at=when)
            return ("success" if res.ok else "warning", res.summary())
        return _act(video_id, token_, fn)

    @app.post("/video/{video_id}/export")
    def export(video_id: int, token_: str = Form("", alias="token")):
        def fn(s: Session, v: Video) -> str:
            out_dir = Path(settings.data_dir) / "exports"
            out_dir.mkdir(parents=True, exist_ok=True)
            pkg = export_manual_package(s, v, out_dir, actor, channels_file=settings.channels_file)
            return f"Manual-upload package written to {pkg}. Follow CHECKLIST.md inside it."
        return _act(video_id, token_, fn)

    @app.post("/video/{video_id}/record-manual")
    def record_manual(video_id: int, token_: str = Form("", alias="token"), youtube_id: str = Form("")):
        def fn(s: Session, v: Video) -> str:
            job = record_manual_upload(s, v, youtube_id, actor)
            return f"Recorded YouTube id {job.platform_video_id}. Confirm the copyright check when Studio's Checks finish."
        return _act(video_id, token_, fn)

    @app.post("/video/{video_id}/manual-schedule")
    def manual_schedule(video_id: int, token_: str = Form("", alias="token"), publish_at_local: str = Form("")):
        def fn(s: Session, v: Video) -> str:
            if not publish_at_local.strip():
                raise ValueError("choose a publish time")
            tz = v.channel.timezone or "UTC"
            when = local_to_utc(datetime.fromisoformat(publish_at_local.strip()), ZoneInfo(tz))
            record_manual_schedule(s, v, when, actor)
            local = utc_to_local(when, tz)
            return (f"Recorded. Now set Visibility -> Schedule in YouTube Studio to exactly "
                    f"{local:%Y-%m-%d %H:%M} ({tz}).")
        return _act(video_id, token_, fn)

    return app


def serve(
    settings: Settings | None = None,
    session_factory: sessionmaker[Session] | None = None,
    publisher_factory: PublisherFactory | None = None,
    host: str | None = None,
    port: int | None = None,
) -> None:
    """Run the dashboard with uvicorn (blocking). Binds ``settings.dashboard_host`` (127.0.0.1 by default)."""
    import uvicorn

    from ytagent.config import get_settings
    from ytagent.db.session import init_db, make_session_factory

    settings = settings or get_settings()
    if session_factory is None:
        engine = init_db()
        session_factory = make_session_factory(engine)
    host = host or settings.dashboard_host
    port = port or settings.dashboard_port
    token = getattr(settings, "dashboard_token", None) or os.environ.get(TOKEN_ENV) or None
    check_bind_allowed(host, token)
    app = create_app(session_factory, settings, publisher_factory, dashboard_token=token or "")
    uvicorn.run(app, host=host, port=port, log_level="info")
