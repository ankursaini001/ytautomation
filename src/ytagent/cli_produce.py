"""``ytagent produce``: Module 8 code-made Shorts and the weekly compilation.

Production commands (``day``, ``compilation``, ``retry``) run as the agent (``agent:production``): they render,
check and queue videos for review, and never approve or publish. ``schedule-approved`` acts as the human operator,
like the ``publish`` commands. Errors are a red message and exit code 1, as everywhere in the CLI.
"""

from __future__ import annotations

import functools
import random
from collections.abc import Callable
from datetime import datetime, time
from pathlib import Path
from typing import Annotated, Any, TypeVar

import click
import typer
from sqlalchemy import select

from ytagent.db.models import (
    Platform,
    ProductionItem,
    ProductionStatus,
    Video,
    VideoFormat,
    VideoStatus,
    utcnow,
)

F = TypeVar("F", bound=Callable[..., Any])

produce_app = typer.Typer(help="Code-made satisfying Shorts (Module 8): render, check, queue for review.",
                          no_args_is_help=True)



def _cli() -> Any:
    """The main CLI module (imported lazily: it registers this sub-app at import time)."""
    from ytagent import cli

    return cli


def _cmd(name: str, **kwargs: Any) -> Callable[[F], F]:
    """Register a command whose user-fixable errors become a red message and exit code 1."""

    def deco(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kw: Any) -> Any:
            from ytagent.production.base import TemplateError
            from ytagent.production.pipeline import ProductionRefused

            try:
                return fn(*args, **kw)
            except (click.exceptions.Exit, click.exceptions.Abort, click.ClickException):
                raise
            except Exception as exc:
                c = _cli()
                if isinstance(exc, (*c._friendly_types(), ProductionRefused, TemplateError)):
                    c._fail(c._describe(exc))
                raise

        produce_app.command(name, **kwargs)(wrapper)
        return fn

    return deco


ChannelOpt = Annotated[str | None, typer.Option("--channel", "-c", help="Channel key. Default: every "
                                                "production channel.")]


def _keys(channel: str | None) -> list[str] | None:
    return [channel] if channel else None


def _print_outcome(o: Any) -> None:
    item = f"item #{o.item_id}" if o.item_id else "-"
    video = f" -> video #{o.video_id}" if o.video_id else ""
    line = f"  {item}{video} [{o.status}] {o.message}"
    if o.status == ProductionStatus.READY.value:
        typer.secho(line, fg=typer.colors.GREEN)
    elif o.status in (ProductionStatus.FAILED.value, ProductionStatus.QA_FAILED.value,
                      ProductionStatus.DUPLICATE.value):
        typer.secho(line, fg=typer.colors.RED)
    else:
        typer.echo(line)


# ---------------------------------------------------------------- templates / preview
@_cmd("templates")
def produce_templates() -> None:
    """List the animation templates (formats) and what each can answer truthfully."""
    from ytagent.production.templates import all_templates

    found = all_templates()
    if not found:
        _cli()._warn("No templates installed.")
        return
    for key, t in sorted(found.items()):
        flags = ", ".join(x for x in ("kid-safe" if t.kid_safe else "general only",
                                      "countable" if t.countable else "") if x)
        typer.secho(f"{key:<18} {t.title}", bold=True)
        min_s = float(getattr(t, "min_duration_s", 0.0) or 0.0)
        typer.echo(f"    series: {t.default_series} | hooks: {', '.join(t.hook_kinds)} | {flags}"
                   + (f" | at least {min_s:g} s" if min_s else ""))
        typer.echo(f"    {t.description}")


@_cmd("preview")
def produce_preview(
    template: str = typer.Argument(..., help="Template key (see `ytagent produce templates`)."),
    seed: int = typer.Option(None, "--seed", help="Random seed (default: random)."),
    seconds: float = typer.Option(12.0, "--seconds", min=0.5, max=180.0, help="Length in seconds."),
    landscape: bool = typer.Option(False, "--landscape", help="16:9 instead of 9:16."),
    fps: int = typer.Option(None, "--fps", min=10, max=60, help="Frame rate (default 60 full / 30 small)."),
    palette: str = typer.Option(None, "--palette", help="Palette name (default: picked from the seed)."),
    full: bool = typer.Option(False, "--full/--small", help="Full resolution (1080x1920 / 1920x1080) or a "
                              "quick quarter-size render."),
    out: Annotated[Path | None, typer.Option("--out", help="Output folder.")] = None,
    voice: bool = typer.Option(True, "--voice/--no-voice", help="Use the learning-layer voice if installed."),
) -> None:
    """Render one scene to an MP4 + PNG keyframes without touching the database, and run QA on it."""
    from ytagent.production import pipeline
    from ytagent.production.spec import Aspect, RenderTarget

    s = _cli()._settings()
    seed = random.randrange(1_000_000) if seed is None else seed
    aspect = Aspect.LANDSCAPE if landscape else Aspect.PORTRAIT
    if full:
        rate = fps or 60
        target = RenderTarget.landscape(rate) if landscape else RenderTarget.short(rate)
    else:
        target = RenderTarget.preview(aspect, fps=fps or 30)
    typer.echo(f"Rendering {template} seed={seed} {seconds:g}s at {target.width}x{target.height}@{target.fps} ...")
    rendered, report = pipeline.preview(template, settings=s, seed=seed, seconds=seconds, target=target,
                                        palette=palette, out_dir=out, voice=voice)
    typer.echo(f"Spec: {pipeline.describe_spec(rendered.spec)}")
    typer.echo(f"Outcome: {rendered.result.outcome or '-'}")
    fps_done = rendered.result.frames / rendered.render_seconds if rendered.render_seconds else 0.0
    typer.echo(f"Rendered {rendered.result.frames} frames in {rendered.render_seconds:.1f}s ({fps_done:.1f} fps)")
    if report.passed:
        _cli()._ok("QA passed.")
    else:
        typer.secho("QA FAILED.", fg=typer.colors.RED)
    for f in report.findings:
        at = f" at {f.t:.1f}s" if f.t is not None else ""
        typer.echo(f"  [{f.severity}] {f.code}{at}: {f.message}")
    typer.echo(f"Video: {rendered.video_path}")
    for p in rendered.keyframe_paths:
        typer.echo(f"Keyframe: {p}")


# ---------------------------------------------------------------- production runs
@_cmd("day")
def produce_day_cmd(
    channel: ChannelOpt = None,
    day: str = typer.Option(None, "--date", help="Channel-local day the Shorts are for (default: tomorrow, per "
                            "production.produce_days_ahead)."),
    count: int = typer.Option(None, "--count", min=1, max=20, help="How many (default: what is still missing)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Plan only: print the specs, render nothing."),
    no_llm: bool = typer.Option(False, "--no-llm", help="Plan and title without the Claude API."),
) -> None:
    """Plan, render and QA the day's Shorts and put each finished one in the approval queue (runs as the agent)."""
    from ytagent import orchestrator

    c = _cli()
    s = c._settings()
    when = c._parse_date(day) if day else None
    outcomes = orchestrator.run_production_day(c._session_factory(s), s, channel_keys=_keys(channel), day=when,
                                               count=count, llm=False if no_llm else None, dry_run=dry_run)
    if not outcomes:
        c._warn("No production channels. Add a production: block to a channel in channels.yaml.")
        return
    failed = 0
    for o in outcomes:
        if not o.ok:
            failed += 1
            typer.secho(f"{o.channel_key}: FAILED - {o.error}", fg=typer.colors.RED)
            continue
        ready = sum(r.status == ProductionStatus.READY.value for r in o.result)
        typer.secho(f"{o.channel_key}: {ready} ready for review" + (" (dry run)" if dry_run else ""), bold=True)
        for r in o.result:
            _print_outcome(r)
        for w in o.warnings:
            c._warn(f"  warning: {w}")
    if not dry_run and any(o.ok and any(r.video_id for r in o.result) for o in outcomes):
        typer.echo("Review them in the dashboard: `ytagent approve serve`, then open /batch.")
    if failed:
        raise typer.Exit(1)


@_cmd("compilation")
def produce_compilation_cmd(
    channel: ChannelOpt = None,
    week_end: str = typer.Option(None, "--week-end", help="Last day of the week (default: last Sunday)."),
    no_llm: bool = typer.Option(False, "--no-llm", help="Title without the Claude API."),
) -> None:
    """Build the weekly landscape compilation from the week's approved Shorts (runs as the agent)."""
    from ytagent import orchestrator

    c = _cli()
    s = c._settings()
    end = c._parse_date(week_end) if week_end else None
    outcomes = orchestrator.run_weekly_compilation(c._session_factory(s), s, channel_keys=_keys(channel),
                                                   week_end=end, llm=False if no_llm else None)
    if not outcomes:
        c._warn("No production channels with weekly_compilation enabled.")
        return
    failed = 0
    for o in outcomes:
        if not o.ok:
            failed += 1
            typer.secho(f"{o.channel_key}: FAILED - {o.error}", fg=typer.colors.RED)
            continue
        typer.secho(f"{o.channel_key}:", bold=True)
        _print_outcome(o.result)
        if o.result.status in (ProductionStatus.FAILED.value, ProductionStatus.QA_FAILED.value):
            failed += 1
    if failed:
        raise typer.Exit(1)


@_cmd("retry")
def produce_retry(item_id: int = typer.Argument(...),
                  no_llm: bool = typer.Option(False, "--no-llm", help="Plan and title without the Claude API.")
                  ) -> None:
    """Retry a failed item: a crash re-renders the same scene; a QA / duplicate rejection re-plans the slot."""
    from ytagent.production import pipeline

    c = _cli()
    s = c._settings()
    outcomes = pipeline.retry_item(c._session_factory(s), item_id, settings=s, llm=False if no_llm else None)
    for o in outcomes:
        _print_outcome(o)
    if not any(o.status == ProductionStatus.READY.value for o in outcomes):
        raise typer.Exit(1)


@_cmd("reset")
def produce_reset(
    channel: str = typer.Option(..., "--channel", "-c", help="Channel key."),
    day: str = typer.Option(..., "--date", help="Plan day of the Shorts (or the week-end day of a compilation)."),
) -> None:
    """Mark a stopped run's in-progress items failed so `produce day` re-makes their slots now (not after 3 h).

    Only use it when no other production run is going.
    """
    from ytagent.production import pipeline

    c = _cli()
    s = c._settings()
    ids = pipeline.reset_day(c._session_factory(s), channel, c._parse_date(day), settings=s)
    if not ids:
        c._warn("Nothing in progress for that day.")
        return
    c._ok(f"Marked {len(ids)} item(s) failed: " + ", ".join(f"#{i}" for i in ids))


@_cmd("prune")
def produce_prune(
    older_than_days: int = typer.Option(30, "--older-than-days", min=8, help="Only items untouched this long."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only show what would be deleted."),
) -> None:
    """Delete render files of failed, QA-failed and duplicate items and of rejected or published videos."""
    from ytagent.production import pipeline

    c = _cli()
    s = c._settings()
    res = pipeline.prune_renders(c._session_factory(s), s, older_than_days=older_than_days, dry_run=dry_run)
    for p in res.paths:
        typer.echo(f"  {p}")
    verb = "Would free" if dry_run else "Freed"
    c._ok(f"{verb} {res.bytes / 1e9:.2f} GB from {len(res.items)} item(s).")


# ---------------------------------------------------------------- inspection
@_cmd("list")
def produce_list(
    channel: ChannelOpt = None,
    day: str = typer.Option(None, "--date", help="Only this plan day (YYYY-MM-DD)."),
    status: Annotated[ProductionStatus | None, typer.Option("--status", case_sensitive=False)] = None,
    limit: int = typer.Option(50, "--limit", min=1),
) -> None:
    """List production items (newest first)."""
    c = _cli()
    s = c._settings()
    with c._session(s) as sess:
        q = select(ProductionItem).order_by(ProductionItem.plan_date.desc(), ProductionItem.id.desc())
        if channel:
            q = q.where(ProductionItem.channel_id == c._channel(sess, channel).id)
        if day:
            q = q.where(ProductionItem.plan_date == c._parse_date(day))
        if status:
            q = q.where(ProductionItem.status == status)
        rows = sess.scalars(q.limit(limit)).all()
        if not rows:
            c._warn("No production items.")
            return
        for it in rows:
            ep = f" #{it.episode}" if it.episode else ""
            vid = f"video #{it.video_id} ({it.video.status.value})" if it.video else "no video"
            slot = "-" if it.slot_index is None else it.slot_index + 1
            typer.echo(f"#{it.id:<5} {it.plan_date} slot {slot} {it.channel.key:<14} {it.format.value:<5} "
                       f"{it.status.value:<10} {it.series or it.template}{ep} - {vid}")
            superseded = (it.plan_notes or {}).get("superseded_by")
            if superseded:
                typer.echo(f"       superseded: the slot was re-made as item #{superseded}")
            elif it.error and it.status != ProductionStatus.READY:
                typer.secho(f"       {it.error.splitlines()[0][:160]}", fg=typer.colors.YELLOW)


@_cmd("show")
def produce_show(item_id: int = typer.Argument(...)) -> None:
    """Show one production item: spec, outcome, QA findings, files and its video."""
    c = _cli()
    s = c._settings()
    with c._session(s) as sess:
        it = sess.get(ProductionItem, item_id)
        if it is None:
            raise LookupError(f"production item {item_id} not found")
        typer.secho(f"Item #{it.id} - {it.channel.key} - {it.format.value} - {it.status.value}", bold=True)
        slot = "-" if it.slot_index is None else it.slot_index + 1
        typer.echo(f"Plan day: {it.plan_date}  slot: {slot}  template: {it.template}  "
                   f"series: {it.series or '-'}{f' #{it.episode}' if it.episode else ''}")
        spec = it.scene_spec or {}
        if spec:
            hook = (spec.get("hook") or {}).get("question", "-")
            typer.echo(f"Seed: {spec.get('seed')}  duration: {spec.get('duration_s')}s  "
                       f"palette: {(spec.get('palette') or {}).get('name')}  hook: {hook}")
            typer.echo(f"Params: {spec.get('params')}")
        if it.compiled_from:
            typer.echo(f"Compiled from items: {', '.join(f'#{i}' for i in it.compiled_from)}")
        for t, label in it.chapters or []:
            typer.echo(f"  chapter {int(t) // 60}:{int(t) % 60:02d} {label}")
        typer.echo(f"Outcome: {it.outcome or '-'}")
        if it.render_seconds:
            typer.echo(f"Render time: {it.render_seconds:.1f}s")
        qa = it.qa or {}
        typer.echo(f"QA: {'passed' if it.qa_passed else 'not passed' if it.qa_passed is False else '-'}")
        for f in qa.get("findings", []):
            typer.echo(f"  [{f.get('severity')}] {f.get('code')}: {f.get('message')}")
        if it.error:
            typer.secho(f"Error: {it.error}", fg=typer.colors.YELLOW)
        typer.echo(f"File: {it.video_path or '-'}")
        if it.video:
            v = it.video
            typer.echo(f"Video #{v.id} [{v.status.value}] {v.title}")
            typer.echo(f"  Made for Kids: {v.made_for_kids}  synthetic media: {v.contains_synthetic_media}")


# ---------------------------------------------------------------- voice
def _voice_files() -> dict[str, str]:
    """Kokoro TTS (Apache-2.0) model files and their download URLs."""
    from ytagent.production.audio import VOICE_MODEL_FILES

    return dict(VOICE_MODEL_FILES)


def _download(url: str, dest: Path) -> None:
    import httpx

    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length") or 0)
        done = 0
        with tmp.open("wb") as fh:
            for chunk in r.iter_bytes(1 << 20):
                fh.write(chunk)
                done += len(chunk)
                if total:
                    typer.echo(f"\r  {dest.name}: {done * 100 // total}%", nl=False)
    typer.echo("")
    tmp.replace(dest)


@_cmd("voice-setup")
def produce_voice_setup(
    download: bool = typer.Option(False, "--download", help="Download the model files now."),
) -> None:
    """Explain (and optionally download) the optional voice that counts and names colors on kids videos."""
    c = _cli()
    s = c._settings()
    target = Path(s.voice_model_dir)
    files = _voice_files()
    typer.echo("The learning-layer voice uses Kokoro TTS (Apache-2.0 model weights, runs offline on the CPU).")
    typer.echo("Without it, videos still render: the counting and color names are shown on screen only.")
    typer.echo(f"Voice: {s.voice_name} (American English). Change with YTAGENT_VOICE_NAME.")
    typer.echo(f"Target folder: {target}")
    for name, url in files.items():
        present = (target / name).is_file()
        typer.echo(f"  {name:<20} {'present' if present else 'missing':<8} {url}")
    try:
        import kokoro_onnx  # noqa: F401
        typer.echo("Python package kokoro-onnx: installed")
    except ImportError:
        c._warn("Python package kokoro-onnx: not installed (pip install kokoro-onnx)")
    if not download:
        typer.echo("Run `ytagent produce voice-setup --download` to fetch the missing files.")
        return
    target.mkdir(parents=True, exist_ok=True)
    for name, url in files.items():
        dest = target / name
        if dest.is_file():
            continue
        typer.echo(f"Downloading {name} ...")
        _download(url, dest)
    c._ok(f"Voice model files are in {target}.")


# ---------------------------------------------------------------- publishing approved videos
@_cmd("schedule-approved")
def produce_schedule_approved(
    channel: ChannelOpt = None,
    platform: Annotated[Platform, typer.Option("--platform", case_sensitive=False)] = Platform.YOUTUBE,
) -> None:
    """Move approved production videos toward publishing (acts as the human operator).

    With the YouTube API audit passed: upload each APPROVED video privately, and schedule each uploaded video whose
    copyright check you confirmed. Before the audit: write the manual-upload package for each APPROVED video and
    print the publish times to set in YouTube Studio (one free slot each, in the channel's own timezone).
    """
    from ytagent.publishing.manual_export import export_manual_package
    from ytagent.publishing.scheduling import NoSlotAvailable, next_publish_slot, video_publish_slots

    if platform != Platform.YOUTUBE:
        raise ValueError("production videos are YouTube-only for now (Made for Kids videos never go to Facebook)")
    c = _cli()
    s = c._settings()
    actor = c._actor(s)
    with c._session(s) as sess:
        q = (select(Video).join(ProductionItem, ProductionItem.video_id == Video.id)
             .where(Video.status.in_([VideoStatus.APPROVED, VideoStatus.UPLOADED_PRIVATE]))
             .order_by(Video.created_at, Video.id))
        if channel:
            q = q.where(Video.channel_id == c._channel(sess, channel).id)
        videos = list(sess.scalars(q).all())
        if not videos:
            c._warn("No approved production videos waiting.")
            return
        if s.youtube_api_audited:
            _schedule_via_api(sess, s, actor, videos)
            return
        approved = [v for v in videos if v.status == VideoStatus.APPROVED]
        reserved: dict[int, list[Any]] = {}
        out_dir = s.data_dir / "exports"
        out_dir.mkdir(parents=True, exist_ok=True)
        rows: list[tuple[Video, Any, Path]] = []
        for v in approved:
            held = reserved.setdefault(v.channel_id, [])
            try:
                when = next_publish_slot(sess, v, Platform.YOUTUBE, video_publish_slots(v, s.channels_file),
                                         after_utc=_earliest(v), reserved=held)
                held.append(when)
            except NoSlotAvailable:
                when = None
            pkg = export_manual_package(sess, v, out_dir, actor, channels_file=s.channels_file)
            if when is not None:
                (pkg / "PUBLISH_AT.txt").write_text(
                    f"Schedule this video for {c._local(when, v.channel.timezone)} "
                    f"({when:%Y-%m-%d %H:%M} UTC).\n", encoding="utf-8")
            rows.append((v, when, pkg))
        for v in videos:
            if v.status == VideoStatus.UPLOADED_PRIVATE:
                c._warn(f"video #{v.id} is uploaded privately: confirm Studio's copyright Checks "
                        f"(`ytagent publish confirm-copyright {v.id} --passed`), then "
                        f"`ytagent publish manual-schedule {v.id} --at <time>`.")
    if not rows:
        return
    c._ok(f"Exported {len(rows)} video(s) for manual upload (API audit pending).")
    typer.echo("Upload each one in YouTube Studio as Private, Made for Kids as shown, and set it to go public at:")
    typer.echo(f"  {'video':<8} {'format':<6} {'publish at (channel time)':<28} package")
    for v, when, pkg in rows:
        at = c._local(when, v.channel.timezone) if when else "no free slot - pick a time"
        fmt = "short" if v.format == VideoFormat.SHORT else "long"
        typer.echo(f"  #{v.id:<7} {fmt:<6} {at:<28} {pkg}")
    typer.echo("After each upload: `ytagent publish record-manual <video> <youtube_id>`, confirm the copyright "
               "check, then `ytagent publish manual-schedule <video> --at <time above>`.")


def _earliest(v: Video) -> datetime:
    """A Short is not published before the day it was made for: max(now, local midnight of its plan day)."""
    from ytagent.publishing.scheduling import local_to_utc

    plan_day = v.production.plan_date if v.production is not None else None
    now = utcnow()
    if plan_day is None or v.format != VideoFormat.SHORT:
        return now
    return max(now, local_to_utc(datetime.combine(plan_day, time()), v.channel.timezone or "UTC"))


def _schedule_via_api(sess: Any, s: Any, actor: str, videos: list[Video]) -> None:
    """Audited API path: upload APPROVED videos privately; schedule uploaded ones whose copyright check passed."""
    from ytagent import factories
    from ytagent.publishing.scheduling import next_publish_slot, video_publish_slots

    c = _cli()
    publisher = factories.build_publisher(sess, s, actor=actor)
    for v in videos:
        if v.status == VideoStatus.APPROVED:
            res = publisher.upload_private(v)
            sess.commit()
            c._ok(f"video #{v.id}: uploaded privately as {res.platform_video_id}. Confirm Studio's copyright "
                  f"Checks with `ytagent publish confirm-copyright {v.id} --passed`, then run this command again.")
        elif v.copyright_check_passed is True:
            when = next_publish_slot(sess, v, Platform.YOUTUBE, video_publish_slots(v, s.channels_file),
                                     after_utc=_earliest(v))
            res = publisher.schedule(v, platforms=[Platform.YOUTUBE], publish_at=when)
            sess.commit()
            (c._ok if res.ok else c._warn)(f"video #{v.id}: {res.summary()}")
        elif v.copyright_check_passed is None:
            typer.echo(f"video #{v.id}: waiting for you to confirm Studio's copyright Checks "
                       f"(`ytagent publish confirm-copyright {v.id} --passed`).")
        else:
            c._warn(f"video #{v.id}: copyright check failed; reject it or request changes.")

