"""Module 8 pipeline: plan -> render -> QA -> uniqueness -> package -> Video in the approval queue.

``produce_day`` makes a channel's Shorts for one channel-local day; ``produce_weekly_compilation`` builds the weekly
landscape long-form video from the week's approved Shorts. Both stop at READY_FOR_REVIEW: a human approves every
video in the dashboard, and nothing here approves, schedules or uploads.

Rows are written in short transactions (one per step), never while a render runs, so a crash leaves consistent
rows. A stopped run (Ctrl+C) marks its unfinished items FAILED as it unwinds; a killed process leaves them PLANNED /
RENDERING, and a later run marks them FAILED once they are :data:`STALE_AFTER` old (``produce reset`` does it at
once). Failed slots are re-planned by the next ``produce day``.

The collaborators (planner, assembly, QA, uniqueness, packaging, compilation, thumbnails, voice) are imported lazily
through the thin module-level proxies below, so tests can replace them on this module.
"""

from __future__ import annotations

import hashlib
import logging
import random
import shutil
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TypeVar

from sqlalchemy import select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.config import ChannelConfig, ProductionConfig, Settings, get_channel_config
from ytagent.db.models import (
    Channel,
    ProductionItem,
    ProductionStatus,
    Video,
    VideoFormat,
    VideoStatus,
    utcnow,
)
from ytagent.db.usage import rollback_preserving_usage
from ytagent.production.spec import HookSpec, RenderTarget, SceneSpec
from ytagent.production.types import Packaging, ProductionOutcome, TrendSignals

log = logging.getLogger(__name__)

__all__ = [
    "COMPILATION_SEGMENT_STATUSES",
    "MAX_ATTEMPTS",
    "MIN_COMPILATION_SEGMENTS",
    "ProductionRefused",
    "PruneResult",
    "RenderJob",
    "SlotRender",
    "channel_today",
    "default_production_day",
    "default_week_end",
    "describe_spec",
    "preview",
    "produce_day",
    "produce_short",
    "produce_weekly_compilation",
    "prune_renders",
    "render_slot",
    "require_production",
    "reset_day",
    "retry_item",
    "spec_fingerprint",
]

SessionFactory = Callable[[], Session]
T = TypeVar("T")

MAX_ATTEMPTS = 2  # per slot: the first plan plus one automatic re-plan after a QA / duplicate rejection
DURATION_TOLERANCE_S = 0.5  # QA accepts this much either side of production.short_duration_s
STALE_AFTER = timedelta(hours=3)  # PLANNED / RENDERING rows older than this were interrupted
MIN_COMPILATION_SEGMENTS = 6
#: Shorts whose videos a human approved (and that are on their way out or already public) go into compilations.
COMPILATION_SEGMENT_STATUSES = (
    VideoStatus.APPROVED, VideoStatus.UPLOADING, VideoStatus.UPLOADED_PRIVATE, VideoStatus.SCHEDULED,
    VideoStatus.PUBLISHED, VideoStatus.MANUAL_EXPORTED,
)
AGENT_ACTOR = audit.agent("production")
_RETRYABLE = (ProductionStatus.QA_FAILED, ProductionStatus.DUPLICATE)
_IN_PROGRESS = (ProductionStatus.PLANNED, ProductionStatus.RENDERING)
INTERRUPTED = "interrupted (the process stopped before the render finished)"


class ProductionRefused(RuntimeError):
    """The channel is not set up for production (missing / disabled block, undecided disclosure ...)."""


# ---------------------------------------------------------------- lazy collaborators (patched in tests)
def plan_day(*args: Any, **kwargs: Any) -> Any:
    from ytagent.production.planner import plan_day as fn

    return fn(*args, **kwargs)


def package_short(*args: Any, **kwargs: Any) -> Packaging:
    from ytagent.production.packaging import package_short as fn

    return fn(*args, **kwargs)


def package_compilation(*args: Any, **kwargs: Any) -> Packaging:
    from ytagent.production.packaging import package_compilation as fn

    return fn(*args, **kwargs)


def render_scene(*args: Any, **kwargs: Any) -> Any:
    from ytagent.production.assembly import render_scene as fn

    return fn(*args, **kwargs)


def run_qa(*args: Any, **kwargs: Any) -> Any:
    from ytagent.production.qa import run_qa as fn

    return fn(*args, **kwargs)


def phash(*args: Any, **kwargs: Any) -> str:
    from ytagent.production.uniqueness import phash as fn

    return fn(*args, **kwargs)


def check_unique(*args: Any, **kwargs: Any) -> list[str]:
    from ytagent.production.uniqueness import check_unique as fn

    return fn(*args, **kwargs)


def build_compilation(*args: Any, **kwargs: Any) -> Any:
    from ytagent.production.compilation import build_compilation as fn

    return fn(*args, **kwargs)


def make_thumbnail(*args: Any, **kwargs: Any) -> Path:
    from ytagent.production.thumbnails import make_thumbnail as fn

    return fn(*args, **kwargs)


def best_frame(*args: Any, **kwargs: Any) -> Path:
    from ytagent.production.thumbnails import best_frame as fn

    return fn(*args, **kwargs)


def get_voice_provider(settings: Settings) -> Any:
    try:
        from ytagent.production.audio import get_voice_provider as fn
    except ImportError as exc:  # audio package not installed / broken: production still runs without a voice
        log.warning("voice unavailable: %s", exc)
        return None
    return fn(settings)


def niche_trends(run: _Run) -> TrendSignals | None:
    """Today's niche popularity signals for the planner (public YouTube data; cached on disk for a day).

    ``None`` when no YouTube API key or authorised channel is available, or when fetching fails: trends only
    nudge template and palette weights, so planning never depends on them.
    """
    import json
    from dataclasses import asdict

    from ytagent import factories
    from ytagent.production.trends import niche_signals

    cache = run.settings.production_dir / "cache" / "trends" / f"{run.key}-{channel_today(run.cfg).isoformat()}.json"
    if cache.is_file():
        try:
            return TrendSignals(**json.loads(cache.read_text(encoding="utf-8")))
        except (ValueError, TypeError):
            cache.unlink(missing_ok=True)
    try:
        with run.session_factory() as s:
            public = factories.public_source(s, run.settings, channel=s.get(Channel, run.channel_id))
            if public is None:
                return None
            signals = niche_signals(public, run.cfg)
            s.commit()  # keep the quota rows of the searches
    except Exception as exc:  # noqa: BLE001 - trends are optional
        log.info("niche trends unavailable for %s: %s", run.key, _err(exc))
        return None
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(asdict(signals)), encoding="utf-8")
    return signals


def get_template(key: str) -> Any:
    from ytagent.production.templates import get_template as fn

    return fn(key)


def spec_fingerprint(spec: SceneSpec) -> str:
    """Viewer-noticeable fingerprint of a spec (template variation key + palette + hook)."""
    from ytagent.production.base import validate_params
    from ytagent.production.spec import fingerprint

    template = get_template(spec.template)
    return fingerprint(spec, template.variation_key(validate_params(template, spec.params)))


# ---------------------------------------------------------------- config / dates
def require_production(cfg: ChannelConfig) -> ProductionConfig:
    """The channel's production block, or :class:`ProductionRefused` with what to change in channels.yaml."""
    prod = cfg.production
    if prod is None:
        raise ProductionRefused(f"channel {cfg.key!r} has no production: block in channels.yaml")
    if not prod.enabled:
        raise ProductionRefused(f"production is disabled for {cfg.key!r} (production.enabled: false)")
    if prod.contains_synthetic_media is None:
        raise ProductionRefused(
            f"{cfg.key}: decide production.contains_synthetic_media in channels.yaml (false for stylised "
            "code-made animation; true only with realistic AI footage or a cloned voice) before producing videos"
        )
    return prod


def channel_today(cfg: ChannelConfig, now: datetime | None = None) -> date:
    """Today's date in the channel's timezone (``now`` is naive UTC)."""
    from ytagent.publishing.scheduling import utc_to_local

    return utc_to_local(now or utcnow(), cfg.tz).date()


def default_production_day(cfg: ChannelConfig, now: datetime | None = None) -> date:
    """The day a run produces for: channel-local today + ``production.produce_days_ahead``."""
    ahead = cfg.production.produce_days_ahead if cfg.production else 0
    return channel_today(cfg, now) + timedelta(days=ahead)


def default_week_end(cfg: ChannelConfig, now: datetime | None = None) -> date:
    """Sunday of the most recent completed Monday..Sunday week, channel-local."""
    today = channel_today(cfg, now)
    return today - timedelta(days=today.weekday() + 1)


def _stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()
    return int(digest[:8], 16) & 0x7FFFFFFF


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def describe_spec(spec: SceneSpec) -> str:
    """One line for logs and the CLI."""
    ep = f" #{spec.episode}" if spec.episode else ""
    hook = f' hook="{spec.hook.question}"' if spec.hook else ""
    return (f"{spec.template} seed={spec.seed} {spec.duration_s:.1f}s palette={spec.palette.name} "
            f"series={spec.series or '-'}{ep}{hook}")


def _fmt_ts(seconds: float) -> str:
    s = int(round(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def _with_chapters(description: str, chapters: list[tuple[float, str]]) -> str:
    """Make sure the description lists the chapters (YouTube needs them, starting at 0:00)."""
    if not chapters or "0:00" in description:
        return description
    lines = [f"{_fmt_ts(t)} {label}" for t, label in chapters]
    return (description.rstrip() + "\n\nChapters:\n" + "\n".join(lines)).strip()


# ---------------------------------------------------------------- render step (in-process or in a worker)
@dataclass
class RenderJob:
    """Everything a (possibly separate) process needs to render one slot. Picklable."""

    item_id: int
    spec: dict[str, Any]  # SceneSpec.model_dump(mode="json")
    target: RenderTarget
    out_dir: Path
    kids: bool
    duration_range: tuple[float, float] | None
    voice: bool
    settings: Settings


@dataclass
class SlotRender:
    """The result of rendering + QA + hashing one slot (plain data, picklable)."""

    video_path: Path
    audio_path: Path | None
    duration_s: float
    outcome: dict[str, Any]
    stats: dict[str, Any]
    chapters: list[list[Any]]
    keyframe_paths: list[Path]
    keyframe_hashes: list[str]
    qa: dict[str, Any]
    qa_passed: bool
    render_seconds: float


def _keyframe_hashes(rendered: Any) -> list[str]:
    keyframes = getattr(getattr(rendered, "probe", None), "keyframes", None) or {}
    return [phash(keyframes[i]) for i in sorted(keyframes)]


def render_slot(job: RenderJob, voice: Any = None) -> SlotRender:
    """Render one scene, run QA and hash its keyframes. No database access (safe in a worker process)."""
    spec = SceneSpec.model_validate(job.spec)
    job.out_dir.mkdir(parents=True, exist_ok=True)
    rendered = render_scene(spec, job.target, job.out_dir, voice=voice, settings=job.settings)
    report = run_qa(rendered, kids=job.kids, duration_range=job.duration_range)
    result = rendered.result
    media = getattr(rendered, "media", None)
    loud = getattr(rendered, "loudness", None)
    stats = dict(result.stats or {})
    stats.update(
        frames=result.frames, glitches=list(result.glitches),
        target=f"{job.target.width}x{job.target.height}@{job.target.fps}",
        keyframes=[str(p) for p in (rendered.keyframe_paths or [])],  # review posters (dashboard)
    )
    if loud is not None:
        stats["loudness"] = {"integrated_lufs": loud.integrated_lufs, "true_peak_dbtp": loud.true_peak_dbtp}
    return SlotRender(
        video_path=Path(rendered.video_path),
        audio_path=Path(rendered.audio_path) if rendered.audio_path else None,
        duration_s=float(media.duration_s if media is not None else result.duration_s),
        outcome=dict(result.outcome or {}),
        stats=stats,
        chapters=[[float(t), str(label)] for t, label in (result.chapters or [])],
        keyframe_paths=[Path(p) for p in (rendered.keyframe_paths or [])],
        keyframe_hashes=_keyframe_hashes(rendered),
        qa=report.to_dict(),
        qa_passed=bool(report.passed),
        render_seconds=float(rendered.render_seconds),
    )


# ---------------------------------------------------------------- run context
@dataclass
class _Run:
    settings: Settings
    session_factory: SessionFactory
    cfg: ChannelConfig
    prod: ProductionConfig
    channel_id: int
    made_for_kids: bool
    actor: str
    llm: Any
    voice: Any = None
    trends: TrendSignals | None = None
    trends_loaded: bool = False
    warnings: list[str] = field(default_factory=list)
    owned: list[int] = field(default_factory=list)  # items this run planned or picked up (failed if it is stopped)

    @property
    def key(self) -> str:
        return self.cfg.key

    def llm_step(self, fn: Callable[[Any], T], what: str) -> T:
        """Run ``fn(llm)``. If that fails but the deterministic path (``fn(None)``) works, the LLM is the problem:
        warn and run without it from now on. If both fail, the deterministic error is raised."""
        if self.llm is None:
            return fn(None)
        try:
            return fn(self.llm)
        except Exception as exc:  # noqa: BLE001 - LLM problems must not stop production
            result = fn(None)
            msg = f"{what}: LLM failed ({_err(exc)}); continuing without the LLM"
            log.warning(msg)
            self.warnings.append(msg)
            self.llm = None
            return result


def _resolve_llm(settings: Settings, channel_id: int, llm: Any) -> Any:
    """``llm`` as given; ``None`` -> try the configured Claude client; ``False`` -> no LLM (deterministic)."""
    if llm is False:
        return None
    if llm is not None:
        return llm
    from ytagent import factories

    built = factories.production_llm(settings, channel_id=channel_id)
    if built is None:
        log.info("production runs without an LLM (deterministic planning and packaging)")
    return built


def _start(session_factory: SessionFactory, channel_key: str, settings: Settings, llm: Any,
           actor: str | None) -> _Run:
    from ytagent.channels import get_channel

    cfg = get_channel_config(channel_key, settings.channels_file)
    prod = require_production(cfg)
    with session_factory() as s:
        ch = get_channel(s, channel_key)
        if ch.made_for_kids != cfg.made_for_kids:
            raise ProductionRefused(
                f"{channel_key}: Made for Kids differs between channels.yaml ({cfg.made_for_kids}) and the database "
                f"({ch.made_for_kids}); run `ytagent channels sync` first"
            )
        channel_id, mfk = ch.id, bool(ch.made_for_kids)
    return _Run(settings=settings, session_factory=session_factory, cfg=cfg, prod=prod, channel_id=channel_id,
                made_for_kids=mfk, actor=actor or AGENT_ACTOR, llm=_resolve_llm(settings, channel_id, llm))


def _load_voice(run: _Run) -> None:
    if run.prod.voice:
        try:
            run.voice = get_voice_provider(run.settings)
        except Exception as exc:  # noqa: BLE001 - the voice layer is optional
            run.warnings.append(f"voice unavailable: {_err(exc)}")
            run.voice = None


# ---------------------------------------------------------------- produce_day
@dataclass
class _Slot:
    item_id: int
    slot_index: int
    attempt: int
    spec: dict[str, Any]
    fingerprint: str


def _new_item(s: Session, run: _Run, day: date, slot_index: int, planned: Any, attempt: int,
              fingerprint: str) -> ProductionItem:
    spec: SceneSpec = planned.spec
    item = ProductionItem(
        channel_id=run.channel_id, format=VideoFormat.SHORT, status=ProductionStatus.PLANNED,
        template=spec.template, series=spec.series or "", episode=spec.episode, plan_date=day,
        slot_index=slot_index, scene_spec=spec.model_dump(mode="json"), fingerprint=fingerprint,
        plan_notes={"rationale": planned.rationale, "hints": audit._jsonable(planned.hints), "attempt": attempt,
                    "planned_slot_index": planned.slot_index},
    )
    s.add(item)
    s.flush()
    run.owned.append(item.id)
    audit.record(s, run.actor, "production.planned", "production_item", item.id, channel=run.key,
                 day=day.isoformat(), slot=slot_index, attempt=attempt, template=spec.template, seed=spec.seed,
                 fingerprint=fingerprint)
    return item


def _recent_fingerprints(s: Session, channel_id: int, days: int = 60) -> set[str]:
    since = utcnow() - timedelta(days=days)
    rows = s.scalars(select(ProductionItem.fingerprint).where(
        ProductionItem.channel_id == channel_id, ProductionItem.created_at >= since,
        ProductionItem.status.in_([ProductionStatus.READY, ProductionStatus.DUPLICATE]),
        ProductionItem.fingerprint != "",
    )).all()
    return set(rows)


def _day_items(s: Session, channel_id: int, day: date) -> list[ProductionItem]:
    return list(s.scalars(select(ProductionItem).where(
        ProductionItem.channel_id == channel_id, ProductionItem.plan_date == day,
        ProductionItem.format == VideoFormat.SHORT,
    ).order_by(ProductionItem.id)).all())


def _mark(run: _Run, item_id: int, status: ProductionStatus, *, error: str = "", action: str | None = None,
          **fields: Any) -> None:
    with run.session_factory() as s:
        item = s.get(ProductionItem, item_id)
        item.status = status
        if error:
            item.error = error[:4000]
        for k, v in fields.items():
            setattr(item, k, v)
        audit.record(s, run.actor, action or f"production.{status.value}", "production_item", item_id,
                     channel=run.key, **({"error": error[:1000]} if error else {}))
        s.commit()


def _is_stale(item: ProductionItem) -> bool:
    """A PLANNED / RENDERING row nobody has touched for :data:`STALE_AFTER` (the run making it was stopped)."""
    return (item.updated_at or item.created_at) < utcnow() - STALE_AFTER


def _fail_interrupted(s: Session, run: _Run, item: ProductionItem) -> None:
    item.status = ProductionStatus.FAILED
    item.error = INTERRUPTED
    audit.record(s, run.actor, "production.failed", "production_item", item.id, channel=run.key, error=INTERRUPTED)


@dataclass
class _DayState:
    free: list[int]  # configured slot indices with no READY or in-progress item
    ready: int  # READY Shorts for the day
    busy: int  # PLANNED / RENDERING items a live run is working on
    next_slot: int  # first slot index after every READY / in-progress item (for --count beyond the slots)


def _day_state(run: _Run, day: date) -> _DayState:
    """Which of the day's slots are free. Interrupted (stale) PLANNED / RENDERING rows are marked FAILED."""
    with run.session_factory() as s:
        occupied: set[int] = set()
        ready = busy = 0
        for item in _day_items(s, run.channel_id, day):
            if item.status in _IN_PROGRESS:
                if _is_stale(item):
                    _fail_interrupted(s, run, item)
                    continue
                busy += 1  # another run is on it
            elif item.status == ProductionStatus.READY:
                ready += 1
            else:
                continue
            occupied.add(item.slot_index if item.slot_index is not None else -1)
        s.commit()
    spd = run.prod.shorts_per_day
    free = [i for i in range(spd) if i not in occupied]
    return _DayState(free, ready, busy, max([spd - 1, *occupied]) + 1)


def _abandon(run: _Run) -> None:
    """Mark this run's unfinished items FAILED (interrupted), so a re-run can re-plan their slots at once."""
    if not run.owned:
        return
    try:
        with run.session_factory() as s:
            for item in s.scalars(select(ProductionItem).where(ProductionItem.id.in_(run.owned),
                                                               ProductionItem.status.in_(_IN_PROGRESS))):
                _fail_interrupted(s, run, item)
            s.commit()
    except Exception:  # noqa: BLE001 - best effort while already unwinding; stale rows are failed after 3 h
        log.exception("could not mark the interrupted production items failed")


def produce_day(
    session_factory: SessionFactory,
    channel_key: str,
    day: date | None = None,
    *,
    settings: Settings,
    llm: Any = None,
    count: int | None = None,
    actor: str | None = None,
    target: RenderTarget | None = None,
    dry_run: bool = False,
) -> list[ProductionOutcome]:
    """Produce a channel's Shorts for ``day`` and put each finished one in the approval queue.

    Args:
        session_factory: callable returning a new Session.
        channel_key: channels.yaml key of a channel with an enabled ``production:`` block.
        day: channel-local day the Shorts are for (default: today + ``produce_days_ahead``).
        settings: runtime settings (paths, encoder, workers, voice model).
        llm: planner/packager LLM; ``None`` builds the configured Claude client (or runs without one when that is
            not possible); ``False`` forces deterministic planning and packaging.
        count: how many Shorts to make (default: ``shorts_per_day`` minus the READY ones already made for ``day``,
            so re-running never duplicates and failed slots are re-planned).
        actor: audit actor (default ``agent:production``).
        target: render target (default 1080x1920 at ``production.fps``).
        dry_run: plan only; returns one ``"planned"`` outcome per spec and writes no production rows.

    Returns:
        One :class:`ProductionOutcome` per item processed (a re-planned slot has one per attempt).

    Raises:
        ProductionRefused: production missing/disabled, disclosure undecided, or channels.yaml out of sync.
        KeyError: unknown channel.
    """
    run = _start(session_factory, channel_key, settings, llm, actor)
    day = day or default_production_day(run.cfg)
    state = _day_state(run, day)
    free = list(state.free)
    n = count if count is not None else min(len(free), run.prod.shorts_per_day - state.ready)
    if n <= 0:
        msg = f"{channel_key} {day}: {state.ready} Short(s) already ready"
        if state.busy:
            msg = (f"{channel_key} {day}: {state.ready} Short(s) ready and {state.busy} still being made by another "
                   f"run; if that run was stopped, run `ytagent produce reset --channel {channel_key} --date {day}`")
        return [ProductionOutcome(None, None, "skipped", f"{msg}; nothing to produce")]
    while len(free) < n:  # explicit --count beyond the configured slots: after every slot already in use
        free.append(max([state.next_slot - 1, *free]) + 1)
    slots = free[:n]
    with session_factory() as s:
        n_existing = len(_day_items(s, run.channel_id, day))
    seed = _stable_seed(channel_key, day.isoformat(), n_existing)

    if dry_run:
        planned = _plan(run, day, n, seed, set(), slots[0], commit=False)
        return [ProductionOutcome(None, None, "planned", f"slot {slot}: {describe_spec(p.spec)}")
                for slot, p in zip(slots, planned, strict=False)]

    _load_voice(run)
    target = target or RenderTarget.short(run.prod.fps)
    outcomes: list[ProductionOutcome] = []
    try:
        queue = _plan_items(run, day, slots, seed)
        while queue:
            results = _render_all(run, day, queue, target)
            next_queue: list[_Slot] = []
            for slot, res in zip(queue, results, strict=True):
                outcome = _finish(run, slot, res)
                outcomes.append(outcome)
                if outcome.status in {s.value for s in _RETRYABLE} and slot.attempt < MAX_ATTEMPTS:
                    try:
                        next_queue.append(_replan(run, day, slot))
                    except Exception as exc:  # noqa: BLE001 - one slot's re-plan failing must not stop the day
                        log.exception("re-plan of %s slot %s failed", channel_key, slot.slot_index)
                        outcomes.append(ProductionOutcome(None, None, ProductionStatus.FAILED.value,
                                                          f"slot {slot.slot_index}: re-plan failed: {_err(exc)}"))
            queue = next_queue
    except BaseException:  # Ctrl+C, a killed worker pool ...: free the slots for the next run right away
        _abandon(run)
        raise
    for w in run.warnings:
        outcomes.append(ProductionOutcome(None, None, "warning", w))
    return outcomes


def _plan(run: _Run, day: date, n: int, seed: int, exclude: set[str], start_slot: int, *,
          commit: bool = True) -> list[Any]:
    """Call the planner in its own session. commit=False (dry run) keeps only the LLM cost rows."""
    from ytagent.llm import bind_usage_session

    if not run.trends_loaded:
        run.trends, run.trends_loaded = niche_trends(run), True
    with run.session_factory() as s:
        try:
            ch = s.get(Channel, run.channel_id)
            exclude = exclude | _recent_fingerprints(s, run.channel_id)
            with bind_usage_session(s):
                planned = run.llm_step(lambda llm: plan_day(
                    s, ch, run.cfg, day, n, llm=llm, rng_seed=seed, exclude_fingerprints=exclude,
                    trends=run.trends, start_slot=start_slot), "planning")
            if commit:
                s.commit()
            else:
                rollback_preserving_usage(s)
        except Exception:
            rollback_preserving_usage(s)
            raise
    if not planned:
        raise RuntimeError(f"the planner returned no Shorts for {run.key} {day}")
    return list(planned)


def _plan_items(run: _Run, day: date, slots: list[int], seed: int) -> list[_Slot]:
    planned = _plan(run, day, len(slots), seed, set(), slots[0])
    out: list[_Slot] = []
    with run.session_factory() as s:
        for slot_index, p in zip(slots, planned, strict=False):
            fp = _fingerprint_of(p)
            item = _new_item(s, run, day, slot_index, p, 1, fp)
            out.append(_Slot(item.id, slot_index, 1, item.scene_spec, fp))
        s.commit()
    return out


def _fingerprint_of(planned: Any) -> str:
    """The planner's fingerprint for a PlannedShort (``hints["fingerprint"]``), else computed from the spec."""
    return str((planned.hints or {}).get("fingerprint") or spec_fingerprint(planned.spec))


def _replan(run: _Run, day: date, failed: _Slot) -> _Slot:
    attempt = failed.attempt + 1
    seed = _stable_seed(run.key, day.isoformat(), failed.slot_index, attempt, failed.item_id)
    planned = _plan(run, day, 1, seed, {failed.fingerprint}, failed.slot_index)[0]
    fp = _fingerprint_of(planned)
    with run.session_factory() as s:
        item = _new_item(s, run, day, failed.slot_index, planned, attempt, fp)
        item.plan_notes = {**item.plan_notes, "replaces_item": failed.item_id}
        s.commit()
        return _Slot(item.id, failed.slot_index, attempt, item.scene_spec, fp)


def _job(run: _Run, day: date, slot: _Slot, target: RenderTarget) -> RenderJob:
    lo, hi = run.prod.short_duration_s
    return RenderJob(
        item_id=slot.item_id, spec=slot.spec, target=target,
        out_dir=run.settings.production_dir / run.key / day.isoformat() / str(slot.item_id),
        kids=run.made_for_kids, duration_range=(lo - DURATION_TOLERANCE_S, hi + DURATION_TOLERANCE_S),
        voice=bool(run.prod.voice), settings=run.settings,
    )


def _render_all(run: _Run, day: date, queue: list[_Slot], target: RenderTarget) -> list[SlotRender | str]:
    """Render every queued slot: in this process, or in worker processes when ``render_workers`` > 1."""
    jobs = [_job(run, day, slot, target) for slot in queue]
    workers = max(1, int(run.settings.render_workers or 1))
    if workers > 1 and len(jobs) > 1:
        from ytagent.production.worker import render_many

        for slot in queue:
            _mark(run, slot.item_id, ProductionStatus.RENDERING, action="production.rendering")
        return render_many(jobs, workers)
    out: list[SlotRender | str] = []
    for slot, job in zip(queue, jobs, strict=True):
        _mark(run, slot.item_id, ProductionStatus.RENDERING, action="production.rendering")
        try:
            out.append(render_slot(job, run.voice))
        except Exception as exc:  # noqa: BLE001 - becomes a FAILED item; the next slot still renders
            log.exception("render of production item %s failed", slot.item_id)
            out.append(f"{_err(exc)}\n{traceback.format_exc(limit=6)}")
    return out


def _finish(run: _Run, slot: _Slot, res: SlotRender | str) -> ProductionOutcome:
    """Record a render result: QA_FAILED / DUPLICATE / FAILED, or package it into a Video for review."""
    if isinstance(res, str):
        _mark(run, slot.item_id, ProductionStatus.FAILED, error=res)
        return ProductionOutcome(slot.item_id, None, ProductionStatus.FAILED.value, res.splitlines()[0])
    try:
        with run.session_factory() as s:
            item = s.get(ProductionItem, slot.item_id)
            item.video_path = str(res.video_path)
            item.audio_path = str(res.audio_path) if res.audio_path else None
            item.outcome = audit._jsonable(res.outcome)
            item.stats = audit._jsonable(res.stats)
            item.chapters = res.chapters
            item.keyframe_hashes = list(res.keyframe_hashes)
            item.qa = audit._jsonable(res.qa)
            item.qa_passed = res.qa_passed
            item.render_seconds = res.render_seconds
            if not res.qa_passed:
                errors = [f"[{f.get('code')}] {f.get('message')}" for f in res.qa.get("findings", [])
                          if f.get("severity") == "error"]
                item.status = ProductionStatus.QA_FAILED
                item.error = "; ".join(errors) or "automatic QA failed"
                audit.record(s, run.actor, "production.qa_failed", "production_item", item.id, channel=run.key,
                             findings=errors)
                s.commit()
                return ProductionOutcome(item.id, None, item.status.value, item.error, res.video_path)
            reasons = check_unique(s, run.channel_id, item.fingerprint, list(res.keyframe_hashes),
                                   exclude_item_id=item.id)
            if reasons:
                item.status = ProductionStatus.DUPLICATE
                item.error = "; ".join(reasons)
                audit.record(s, run.actor, "production.duplicate", "production_item", item.id, channel=run.key,
                             reasons=reasons)
                s.commit()
                return ProductionOutcome(item.id, None, item.status.value, item.error, res.video_path)
            audit.record(s, run.actor, "production.rendered", "production_item", item.id, channel=run.key,
                         render_seconds=round(res.render_seconds, 2), duration_s=round(res.duration_s, 2))
            s.commit()
        return _to_review(run, slot, res)
    except Exception as exc:  # noqa: BLE001 - packaging / DB problem: FAILED, next slot continues
        log.exception("finishing production item %s failed", slot.item_id)
        _mark(run, slot.item_id, ProductionStatus.FAILED, error=_err(exc))
        return ProductionOutcome(slot.item_id, None, ProductionStatus.FAILED.value, _err(exc))


def _to_review(run: _Run, slot: _Slot, res: SlotRender) -> ProductionOutcome:
    """Package the Short, create its Video (DRAFT -> READY_FOR_REVIEW) and mark the item READY."""
    from ytagent.llm import bind_usage_session
    from ytagent.pipeline import states

    spec = SceneSpec.model_validate(slot.spec)
    with run.session_factory() as s:
        try:
            with bind_usage_session(s):
                pkg = run.llm_step(lambda llm: package_short(spec, res.outcome, run.cfg, llm=llm), "packaging")
            item = s.get(ProductionItem, slot.item_id)
            ch = s.get(Channel, run.channel_id)
            v = _new_video(s, run, ch, pkg, VideoFormat.SHORT, res.video_path, res.duration_s, [])
            item.video = v
            item.status = ProductionStatus.READY
            item.error = ""
            s.flush()
            audit.record(s, run.actor, "production.ready", "production_item", item.id, channel=run.key,
                         video_id=v.id, outcome=res.outcome)
            states.transition(s, v, VideoStatus.READY_FOR_REVIEW, run.actor,
                              reason="code-rendered Short passed automatic QA and the uniqueness check")
            s.commit()
            return ProductionOutcome(item.id, v.id, ProductionStatus.READY.value, pkg.title, res.video_path)
        except Exception:
            rollback_preserving_usage(s)
            raise


def _new_video(s: Session, run: _Run, ch: Channel, pkg: Packaging, fmt: VideoFormat, path: Path,
               duration_s: float, thumbs: list[str]) -> Video:
    """A DRAFT Video with the human-owned compliance settings inherited from channels.yaml (audited)."""
    v = Video(
        channel=ch, format=fmt, status=VideoStatus.DRAFT, title=pkg.title.strip(),
        title_options=[t for t in pkg.title_options if t], description=pkg.description, tags=list(pkg.tags),
        language=run.cfg.language, category_id=run.cfg.youtube_category_id, file_path=str(path),
        duration_s=round(float(duration_s), 2), made_for_kids=bool(ch.made_for_kids),
        contains_synthetic_media=run.prod.contains_synthetic_media, thumbnail_paths=thumbs,
        chosen_thumbnail=thumbs[0] if thumbs else None,
    )
    s.add(v)
    s.flush()
    audit.record(s, run.actor, "production.video_created", "video", v.id, channel=run.key, format=fmt.value,
                 made_for_kids=v.made_for_kids, made_for_kids_source="inherited from the channel's made_for_kids "
                 "(channels.yaml, human-owned)", contains_synthetic_media=v.contains_synthetic_media,
                 disclosure_source="production.contains_synthetic_media (channels.yaml, human-owned)")
    return v


def produce_short(run: _Run, day: date, slot: _Slot, target: RenderTarget) -> ProductionOutcome:
    """Render and finish one planned slot in this process (used by :func:`retry_item`)."""
    return _finish(run, slot, _render_all(run, day, [slot], target)[0])


# ---------------------------------------------------------------- retry
def retry_item(session_factory: SessionFactory, item_id: int, *, settings: Settings, llm: Any = None,
               actor: str | None = None, target: RenderTarget | None = None) -> list[ProductionOutcome]:
    """Retry one Short that did not make it to review.

    FAILED (a crash): re-render the same spec on the same row. QA_FAILED / DUPLICATE: the same spec would fail
    the same way (rendering is deterministic), so its slot is re-planned as a new item. Refused
    (:class:`ProductionRefused`) when the slot was already re-made, or is being made by another run.
    """
    with session_factory() as s:
        item = s.get(ProductionItem, item_id)
        if item is None:
            raise LookupError(f"production item {item_id} not found")
        if item.format != VideoFormat.SHORT:
            raise ValueError("only Shorts can be retried; run `ytagent produce compilation` for compilations")
        status, day, slot_index = item.status, item.plan_date, item.slot_index or 0
        key = item.channel.key
        spec, fp, attempt = dict(item.scene_spec), item.fingerprint, int((item.plan_notes or {}).get("attempt", 1))
    if status not in (ProductionStatus.FAILED, *_RETRYABLE):
        raise ValueError(f"item {item_id} is {status.value}; only failed, QA-failed or duplicate items are retried")
    run = _start(session_factory, key, settings, llm, actor)
    _refuse_if_slot_taken(run, item_id)
    target = target or RenderTarget.short(run.prod.fps)
    _load_voice(run)
    try:
        if status == ProductionStatus.FAILED:
            _mark(run, item_id, ProductionStatus.PLANNED, action="production.retry")
            run.owned.append(item_id)
            slot = _Slot(item_id, slot_index, attempt, spec, fp)
        else:
            slot = _replan(run, day, _Slot(item_id, slot_index, attempt, spec, fp))
        return [produce_short(run, day, slot, target)]
    except BaseException:
        _abandon(run)
        raise


def _refuse_if_slot_taken(run: _Run, item_id: int) -> None:
    """Refuse a retry when the item's slot was already re-made (READY) or is being made by a live run, so a day
    never gets two Shorts in one slot. A READY replacement marks the retried item as superseded."""
    with run.session_factory() as s:
        item = s.get(ProductionItem, item_id)
        holder = next((other for other in _day_items(s, run.channel_id, item.plan_date)
                       if other.id != item.id and other.slot_index == item.slot_index
                       and (other.status == ProductionStatus.READY
                            or (other.status in _IN_PROGRESS and not _is_stale(other)))), None)
        if holder is None:
            return
        slot = "-" if item.slot_index is None else item.slot_index + 1
        if holder.status == ProductionStatus.READY:
            msg = f"slot {slot} of {item.plan_date} was already re-made as item #{holder.id}"
            item.plan_notes = {**(item.plan_notes or {}), "superseded_by": holder.id}
            audit.record(s, run.actor, "production.superseded", "production_item", item.id, channel=run.key,
                         superseded_by=holder.id)
            s.commit()
        else:
            msg = f"slot {slot} of {item.plan_date} is being made right now as item #{holder.id}"
    raise ProductionRefused(f"{msg}; item #{item_id} is not retried")


def reset_day(session_factory: SessionFactory, channel_key: str, day: date, *, settings: Settings,
              actor: str | None = None) -> list[int]:
    """Mark the day's PLANNED / RENDERING items FAILED (Shorts for ``day``, or a compilation whose week ends then).

    For a run that was stopped less than :data:`STALE_AFTER` ago: its items still look in progress, so
    ``produce day`` would wait for them. Use it only while no other production run is going. Returns the ids.
    """
    run = _start(session_factory, channel_key, settings, False, actor)
    with session_factory() as s:
        items = s.scalars(select(ProductionItem).where(
            ProductionItem.channel_id == run.channel_id, ProductionItem.plan_date == day,
            ProductionItem.status.in_(_IN_PROGRESS),
        ).order_by(ProductionItem.id)).all()
        for item in items:
            item.status = ProductionStatus.FAILED
            item.error = f"reset by {run.actor} (the run making it was stopped)"
            audit.record(s, run.actor, "production.failed", "production_item", item.id, channel=channel_key,
                         error=item.error, reset=True)
        s.commit()
        return [i.id for i in items]


# ---------------------------------------------------------------- disk retention
MIN_PRUNE_AGE_DAYS = 8  # a week's Shorts must survive until its compilation (which may pillarbox the files)
_DEAD_ITEMS = (ProductionStatus.FAILED, ProductionStatus.QA_FAILED, ProductionStatus.DUPLICATE)
_DONE_VIDEOS = (VideoStatus.REJECTED, VideoStatus.PUBLISHED)


@dataclass
class PruneResult:
    items: list[int] = field(default_factory=list)
    paths: list[Path] = field(default_factory=list)
    bytes: int = 0


def _render_dir(settings: Settings, item: ProductionItem) -> Path:
    base = settings.production_dir / item.channel.key
    if item.format == VideoFormat.LONG:
        return base / "compilations" / str(item.id)
    return base / item.plan_date.isoformat() / str(item.id)


def prune_renders(session_factory: SessionFactory, settings: Settings, *, older_than_days: int = 30,
                  dry_run: bool = False, actor: str | None = None) -> PruneResult:
    """Delete the render folders of items that can no longer be published: failed, QA-failed and duplicate items,
    and READY items whose video was rejected or is already published, untouched for ``older_than_days``.

    Videos waiting for review, approved, scheduled or exported keep their files. Only folders inside
    ``settings.production_dir`` are removed; each pruned item gets a ``production.pruned`` audit row.
    """
    if older_than_days < MIN_PRUNE_AGE_DAYS:
        raise ValueError(f"older_than_days must be at least {MIN_PRUNE_AGE_DAYS}")
    cutoff = utcnow() - timedelta(days=older_than_days)
    root = settings.production_dir.resolve()
    result = PruneResult()
    with session_factory() as s:
        items = s.scalars(select(ProductionItem).where(ProductionItem.updated_at < cutoff)
                          .order_by(ProductionItem.id)).all()
        for item in items:
            video = item.video
            dead = item.status in _DEAD_ITEMS or (
                item.status == ProductionStatus.READY and video is not None and video.status in _DONE_VIDEOS
                and (video.updated_at or video.created_at) < cutoff)
            folder = _render_dir(settings, item).resolve()
            if not dead or not folder.is_dir() or not folder.is_relative_to(root) or folder == root:
                continue
            size = sum(f.stat().st_size for f in folder.rglob("*") if f.is_file())
            result.items.append(item.id)
            result.paths.append(folder)
            result.bytes += size
            if dry_run:
                continue
            shutil.rmtree(folder, ignore_errors=True)
            item.stats = {**(item.stats or {}), "pruned_at": utcnow().isoformat(timespec="seconds")}
            audit.record(s, actor or AGENT_ACTOR, "production.pruned", "production_item", item.id,
                         channel=item.channel.key, path=str(folder), bytes=size)
        s.commit()
    return result


# ---------------------------------------------------------------- weekly compilation
def _segment_label(item: ProductionItem) -> str:
    if item.series and item.episode:
        return f"{item.series} #{item.episode}"
    return item.series or item.template.replace("_", " ").title()


def produce_weekly_compilation(
    session_factory: SessionFactory,
    channel_key: str,
    week_end: date | None = None,
    *,
    settings: Settings,
    llm: Any = None,
    actor: str | None = None,
    target: RenderTarget | None = None,
) -> ProductionOutcome:
    """Build the landscape compilation of a week's approved Shorts and put it in the approval queue.

    The week is the 7 days ending ``week_end`` (default: the most recent completed Monday..Sunday, channel-local).
    Segments are the week's Short items whose Video a human approved (approved, uploading, uploaded, scheduled,
    published or exported; never rejected or sent back), ordered by publish time then id. Fewer than
    :data:`MIN_COMPILATION_SEGMENTS` -> ``"skipped"``. A week that already has a READY compilation is skipped too.
    """
    run = _start(session_factory, channel_key, settings, llm, actor)
    if not run.prod.weekly_compilation:
        return ProductionOutcome(None, None, "skipped", f"{channel_key}: production.weekly_compilation is off")
    week_end = week_end or default_week_end(run.cfg)
    week_start = week_end - timedelta(days=6)
    label = f"Week of {week_start:%B} {week_start.day}, {week_start.year}"
    with session_factory() as s:
        existing = s.scalars(select(ProductionItem).where(
            ProductionItem.channel_id == run.channel_id, ProductionItem.format == VideoFormat.LONG,
            ProductionItem.template == "compilation", ProductionItem.plan_date == week_end,
            ProductionItem.status.in_([ProductionStatus.READY, *_IN_PROGRESS]),
        ).order_by(ProductionItem.id)).all()
        done = next((c for c in existing if c.status == ProductionStatus.READY), None)
        if done is not None:
            return ProductionOutcome(done.id, done.video_id, "skipped",
                                     f"{channel_key}: compilation for {label} already exists (item #{done.id})")
        busy = None
        for c in existing:
            if _is_stale(c):
                _fail_interrupted(s, run, c)
            else:
                busy = c
        s.commit()
        if busy is not None:
            return ProductionOutcome(busy.id, None, "skipped",
                                     f"{channel_key}: compilation for {label} is being built by another run (item "
                                     f"#{busy.id}); if that run was stopped, run `ytagent produce reset --channel "
                                     f"{channel_key} --date {week_end}`")
        rows = s.execute(
            select(ProductionItem, Video).join(Video, ProductionItem.video_id == Video.id).where(
                ProductionItem.channel_id == run.channel_id, ProductionItem.format == VideoFormat.SHORT,
                ProductionItem.status == ProductionStatus.READY,
                ProductionItem.plan_date >= week_start, ProductionItem.plan_date <= week_end,
                Video.status.in_(COMPILATION_SEGMENT_STATUSES),
            )
        ).all()
        rows = sorted(rows, key=lambda r: ((r[1].scheduled_publish_at or r[1].published_at) is None,
                                           r[1].scheduled_publish_at or r[1].published_at or datetime.min,
                                           r[0].id))
        segments = [(item.id, SceneSpec.model_validate(item.scene_spec), dict(item.outcome or {}),
                     Path(item.video_path or ""), _segment_label(item)) for item, _v in rows]
    if len(segments) < MIN_COMPILATION_SEGMENTS:
        return ProductionOutcome(None, None, "skipped",
                                 f"{channel_key}: only {len(segments)} approved Short(s) in {label}; a compilation "
                                 f"needs at least {MIN_COMPILATION_SEGMENTS}")

    _load_voice(run)
    target = target or RenderTarget.landscape(run.prod.fps)
    with session_factory() as s:
        item = ProductionItem(
            channel_id=run.channel_id, format=VideoFormat.LONG, status=ProductionStatus.RENDERING,
            template="compilation", series="Weekly Compilation", plan_date=week_end,
            compiled_from=[seg[0] for seg in segments],
            plan_notes={"week_start": week_start.isoformat(), "week_end": week_end.isoformat(), "label": label,
                        "iso_week": f"{week_start.isocalendar().year}-W{week_start.isocalendar().week:02d}"},
        )
        s.add(item)
        s.flush()
        audit.record(s, run.actor, "production.compilation_started", "production_item", item.id,
                     channel=run.key, week=label, segments=item.compiled_from)
        s.commit()
        item_id = item.id
    run.owned.append(item_id)
    try:
        return _compile(run, item_id, segments, label, target)
    except Exception as exc:  # noqa: BLE001 - recorded on the item; the caller sees a FAILED outcome
        log.exception("weekly compilation for %s failed", channel_key)
        _mark(run, item_id, ProductionStatus.FAILED, error=_err(exc))
        return ProductionOutcome(item_id, None, ProductionStatus.FAILED.value, _err(exc))
    except BaseException:
        _abandon(run)
        raise


#: Outcome fields a viewer sees or hears (the reveal card, the spoken answer, the packaging's numbers and colors).
ANSWER_KEYS = ("winner_color", "final_count", "answer_text")


def _changed_outcomes(segments: list[tuple], comp: Any) -> list[Any]:
    """QA errors for re-rendered scenes whose outcome differs from the Short's stored one (template code changed
    between the Short and the compilation), so the long-form video never shows another answer than it claims."""
    from ytagent.production.types import QAFinding

    out = []
    for i, (seg, got) in enumerate(zip(segments, getattr(comp, "scene_outcomes", None) or [], strict=False)):
        if got is None:  # pillarboxed original Short: exactly what was approved
            continue
        stored = seg[2]
        diff = [k for k in ANSWER_KEYS if k in stored and got.get(k) != stored[k]]
        if diff:
            t = float(comp.chapters[i][0]) if i < len(comp.chapters) else None
            shown = ", ".join(f"{k} {stored[k]!r} -> {got.get(k)!r}" for k in diff)
            out.append(QAFinding("outcome_changed", "error",
                                 f"scene {i + 1} (item #{seg[0]}) re-rendered with a different outcome: {shown}", t))
    return out


def _compile(run: _Run, item_id: int, segments: list[tuple], label: str, target: RenderTarget) -> ProductionOutcome:
    from ytagent.llm import bind_usage_session
    from ytagent.pipeline import states

    out_dir = run.settings.production_dir / run.key / "compilations" / str(item_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    specs = [seg[1] for seg in segments]
    comp = build_compilation(
        specs, out_dir, title=f"{run.cfg.name}: {label}", target=target,
        rerender=run.prod.compilation_rerender_landscape, source_videos=[seg[3] for seg in segments],
        labels=[seg[4] for seg in segments], voice=run.voice, settings=run.settings,
    )
    report = run_qa(comp, kids=run.made_for_kids, duration_range=None)
    changed = _changed_outcomes(segments, comp)
    if changed:  # the description and titles were written from the stored outcomes: they must still be true
        report.findings.extend(changed)
        report.passed = False
    chapters = [[float(t), str(lbl)] for t, lbl in comp.chapters]
    fields = dict(video_path=str(comp.video_path), chapters=chapters, qa=audit._jsonable(report.to_dict()),
                  qa_passed=bool(report.passed), render_seconds=float(comp.render_seconds),
                  stats={"segments": len(segments), "duration_s": round(float(comp.duration_s), 2)})
    if not report.passed:
        errors = "; ".join(f"[{f.code}] {f.message}" for f in report.errors) or "automatic QA failed"
        _mark(run, item_id, ProductionStatus.QA_FAILED, error=errors, **fields)
        return ProductionOutcome(item_id, None, ProductionStatus.QA_FAILED.value, errors, Path(comp.video_path))
    frames = list(comp.keyframe_paths)
    if not frames:
        raise RuntimeError("the compilation produced no keyframes for a thumbnail")
    thumb = make_thumbnail(best_frame(frames), out_dir / "thumbnail.png",
                           text=f"{len(segments)} Satisfying Videos", palette=specs[0].palette)
    shutil.rmtree(out_dir / "segments", ignore_errors=True)  # keyframes were only needed for the thumbnail
    with run.session_factory() as s:
        try:
            with bind_usage_session(s):
                pkg = run.llm_step(lambda llm: package_compilation(
                    [(seg[1], seg[2]) for seg in segments], [tuple(c) for c in chapters], run.cfg, label, llm=llm),
                    "compilation packaging")
            pkg = Packaging(pkg.title, pkg.title_options, _with_chapters(pkg.description, comp.chapters), pkg.tags)
            item = s.get(ProductionItem, item_id)
            for k, v in fields.items():
                setattr(item, k, v)
            ch = s.get(Channel, run.channel_id)
            v = _new_video(s, run, ch, pkg, VideoFormat.LONG, Path(comp.video_path), comp.duration_s, [str(thumb)])
            item.video = v
            item.status = ProductionStatus.READY
            s.flush()
            audit.record(s, run.actor, "production.ready", "production_item", item_id, channel=run.key,
                         video_id=v.id, compilation=True, segments=len(segments))
            states.transition(s, v, VideoStatus.READY_FOR_REVIEW, run.actor,
                              reason="weekly compilation passed automatic QA")
            s.commit()
            return ProductionOutcome(item_id, v.id, ProductionStatus.READY.value, pkg.title, Path(comp.video_path))
        except Exception:
            rollback_preserving_usage(s)
            raise


# ---------------------------------------------------------------- preview (no database)
_DEFAULT_HOOKS = {
    "winner_color": "Which color wins?",
    "final_count": "How many will there be?",
    "duration": "How long will it take?",
}


def preview(
    template_key: str,
    *,
    settings: Settings,
    seed: int = 1,
    seconds: float = 12.0,
    target: RenderTarget | None = None,
    palette: str | None = None,
    out_dir: Path | None = None,
    voice: bool = True,
    kids: bool = True,
) -> tuple[Any, Any]:
    """Render one scene to an MP4 + keyframes without touching the database. Returns ``(RenderedScene, QAReport)``."""
    from ytagent.production.palettes import PALETTES, get_palette
    from ytagent.production.planner import TEMPLATE_HOOKS

    template = get_template(template_key)
    rng = random.Random(seed)
    params = template.sample_params(rng)
    if palette:
        pal = get_palette(palette)
    else:  # same rule as the planner: light backgrounds only for templates that suit them
        from ytagent.production.planner import _is_light, _light_ok

        names = [n for n in sorted(PALETTES) if _light_ok(template) or not _is_light(n)]
        pal = get_palette(names[rng.randrange(len(names))])
    check = getattr(template, "supports_hook", None)
    kind = next((k for k in template.hook_kinds
                 if k in _DEFAULT_HOOKS and (not callable(check) or check(params, k, pal))), None)
    spec = SceneSpec(
        template=template.key, seed=seed, duration_s=seconds, params=params.model_dump(mode="json"), palette=pal,
        hook=HookSpec(question=(TEMPLATE_HOOKS.get((template.key, kind)) or (_DEFAULT_HOOKS[kind],))[0],
                      answer_kind=kind) if kind else None,
        series=template.default_series, episode=None,
    )
    out_dir = out_dir or settings.production_dir / "previews" / f"{template.key}_{seed}"
    rendered = render_scene(spec, target or RenderTarget.preview(), out_dir,
                            voice=get_voice_provider(settings) if voice else None, settings=settings)
    return rendered, run_qa(rendered, kids=kids, duration_range=None)
