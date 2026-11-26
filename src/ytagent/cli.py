"""``ytagent`` command-line interface.

Every command run from the CLI acts as the human operator, ``audit.human(settings.approver_name)``, and every
state change is audited. Guardrail, state-machine, credential and quota problems are shown as a red message with
exit code 1 instead of a traceback.

Heavy dependencies (Google API client, Anthropic SDK, Graph client) are imported inside the commands that need
them, so ``ytagent --help``, ``init``, ``channels`` and the video commands work before anything is connected.
"""

from __future__ import annotations

import functools
import logging
import shutil
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, TypeVar
from zoneinfo import ZoneInfo

import click
import typer
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ytagent import audit
from ytagent.cli_produce import produce_app
from ytagent.config import PROJECT_ROOT, Settings, get_settings, load_api_env
from ytagent.db.models import (
    CitationKind,
    CostCategory,
    PermissionRecord,
    PermissionType,
    Platform,
    PublishStatus,
    QuotaUsage,
    SourceCitation,
    Topic,
    Video,
    VideoFormat,
    VideoStatus,
)

F = TypeVar("F", bound=Callable[..., Any])

app = typer.Typer(
    name="ytagent",
    help="YouTube & Facebook content agent: research, approval-gated publishing, analytics.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)
channels_app = typer.Typer(help="Mirror config/channels.yaml into the database.", no_args_is_help=True)
youtube_app = typer.Typer(help="YouTube OAuth and quota.", no_args_is_help=True)
facebook_app = typer.Typer(help="Facebook Page connection.", no_args_is_help=True)
analytics_app = typer.Typer(help="Metric sync and imports.", no_args_is_help=True)
cost_app = typer.Typer(help="Cost ledger (net revenue = payouts - costs).", no_args_is_help=True)
policy_event_app = typer.Typer(help="Copyright claims, strikes, policy warnings.", no_args_is_help=True)
report_app = typer.Typer(help="Weekly KPI and monthly net-revenue reports.", no_args_is_help=True)
research_app = typer.Typer(help="Trend research, weekly backlog and paste-a-URL analysis.", no_args_is_help=True)
video_app = typer.Typer(help="Register and prepare videos for review.", no_args_is_help=True)
approve_app = typer.Typer(help="Approval queue dashboard.", no_args_is_help=True)
publish_app = typer.Typer(help="Upload, schedule and the manual-upload fallback.", no_args_is_help=True)
policy_app = typer.Typer(help="Monthly YouTube / Meta policy page check.", no_args_is_help=True)
scheduler_app = typer.Typer(help="Background jobs.", no_args_is_help=True)

for _sub, _name in (
    (channels_app, "channels"), (youtube_app, "youtube"), (facebook_app, "facebook"),
    (analytics_app, "analytics"), (cost_app, "cost"), (policy_event_app, "policy-event"), (report_app, "report"),
    (research_app, "research"), (video_app, "video"), (approve_app, "approve"), (publish_app, "publish"),
    (policy_app, "policy"), (scheduler_app, "scheduler"), (produce_app, "produce"),
):
    app.add_typer(_sub, name=_name)

#: ``--channel/-c`` repeatable channel filter (default: every channel).
ChannelsOpt = Annotated[
    list[str] | None, typer.Option("--channel", "-c", help="Channel key (repeatable). Default: all.")
]
EDITABLE_STATES = (VideoStatus.DRAFT, VideoStatus.CHANGES_REQUESTED, VideoStatus.READY_FOR_REVIEW)
POLICY_KINDS = ("claim", "strike", "policy_warning", "monetisation_change")


# ---------------------------------------------------------------- plumbing
def _settings() -> Settings:
    return get_settings()


def _actor(settings: Settings) -> str:
    return audit.human(settings.approver_name)


def _engine(settings: Settings) -> Any:
    from ytagent.db.session import get_engine, init_db

    settings.ensure_dirs()
    return init_db(get_engine(settings.database_url))


@contextmanager
def _session(settings: Settings) -> Iterator[Session]:
    from ytagent.db.session import session_scope

    with session_scope(_engine(settings)) as s:
        yield s


def _session_factory(settings: Settings) -> Any:
    from ytagent.db.session import make_session_factory

    return make_session_factory(_engine(settings))


def _ok(msg: str) -> None:
    typer.secho(msg, fg=typer.colors.GREEN)


def _warn(msg: str) -> None:
    typer.secho(msg, fg=typer.colors.YELLOW)


def _fail(msg: str) -> None:
    typer.secho(msg, fg=typer.colors.RED, err=True)
    raise typer.Exit(1)


def _friendly_types() -> tuple[type[BaseException], ...]:
    """Exceptions shown as a red one-liner (user-fixable problems), imported lazily."""
    from ytagent.guardrails import GuardrailViolation, ProtectedSettingError
    from ytagent.pipeline.states import InvalidTransition
    from ytagent.publishing.publisher import PublishError
    from ytagent.publishing.scheduling import NoSlotAvailable

    types: list[type[BaseException]] = [
        GuardrailViolation, ProtectedSettingError, InvalidTransition, PublishError, NoSlotAvailable,
        FileNotFoundError, FileExistsError, KeyError, ValueError, LookupError, PermissionError,
    ]
    try:
        from ytagent.platforms.youtube import (
            ApiNotAuditedError,
            NotAuthorizedError,
            QuotaExceeded,
            ScheduleError,
            UploadError,
            WrongChannelError,
        )

        types += [ApiNotAuditedError, NotAuthorizedError, QuotaExceeded, ScheduleError, UploadError,
                  WrongChannelError]
    except ImportError:  # pragma: no cover - google libs are hard dependencies
        pass
    try:
        from ytagent.platforms.facebook import (
            FacebookAPIError,
            FacebookScheduleError,
            FacebookTokenMissing,
            FacebookUploadError,
        )

        types += [FacebookAPIError, FacebookScheduleError, FacebookTokenMissing, FacebookUploadError]
    except ImportError:  # pragma: no cover
        pass
    from ytagent.analytics.sync import SyncError
    from ytagent.llm import LLMError

    types += [SyncError, LLMError]
    return tuple(types)


def _describe(exc: BaseException) -> str:
    from ytagent.guardrails import GuardrailViolation

    if isinstance(exc, GuardrailViolation):
        return "Blocked by guardrails:\n" + "\n".join(f"  - {v}" for v in exc.violations)
    if isinstance(exc, KeyError) and exc.args:
        return f"Error: {exc.args[0]}"
    return f"Error: {exc}"


def _cmd(group: typer.Typer, name: str | None = None, **kwargs: Any) -> Callable[[F], F]:
    """Register a command whose user-fixable errors become a red message and exit code 1."""

    def deco(fn: F) -> F:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kw: Any) -> Any:
            try:
                return fn(*args, **kw)
            except (click.exceptions.Exit, click.exceptions.Abort, click.ClickException):
                raise
            except Exception as exc:
                if isinstance(exc, _friendly_types()):
                    _fail(_describe(exc))
                raise

        group.command(name, **kwargs)(wrapper)
        return fn

    return deco


def _video(session: Session, video_id: int) -> Video:
    v = session.get(Video, video_id)
    if v is None:
        raise LookupError(f"video {video_id} not found")
    return v


def _channel(session: Session, key: str) -> Any:
    from ytagent.channels import get_channel

    return get_channel(session, key)


def _parse_date(value: str | None, default: date | None = None) -> date:
    if not value:
        if default is None:
            raise ValueError("a date is required (YYYY-MM-DD)")
        return default
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"bad date {value!r}; use YYYY-MM-DD") from exc


def _parse_when(value: str, tz: str) -> datetime:
    """ISO time -> naive UTC. A time without an offset is read in the channel's own timezone."""
    from ytagent.publishing.scheduling import local_to_utc

    try:
        dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"bad time {value!r}; use ISO format, e.g. 2026-12-01T15:00 (channel local time)") from exc
    if dt.tzinfo is None:
        return local_to_utc(dt, ZoneInfo(tz or "UTC"))
    return dt.astimezone(UTC).replace(tzinfo=None)


def _local(dt: datetime | None, tz: str) -> str:
    if dt is None:
        return "-"
    from ytagent.publishing.scheduling import utc_to_local

    return f"{utc_to_local(dt, tz):%Y-%m-%d %H:%M %Z}"


def _print_outcomes(outcomes: list[Any], describe: Callable[[Any], str]) -> int:
    failures = 0
    for o in outcomes:
        label = f"{o.channel_key}/{o.platform}" if o.platform else o.channel_key
        if o.ok:
            _ok(f"{label}: {describe(o)}")
        else:
            failures += 1
            typer.secho(f"{label}: FAILED - {o.error}", fg=typer.colors.RED)
        for w in o.warnings:
            _warn(f"  warning: {w}")
    return failures


@app.callback()
def main(verbose: bool = typer.Option(False, "--verbose", "-v", help="Log debug output.")) -> None:
    """YouTube & Facebook content agent. Nothing goes public without a human approval."""
    logging.basicConfig(level=logging.DEBUG if verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    _safe_stdout()
    load_api_env()


def _safe_stdout() -> None:
    """Titles may contain emoji; a Windows console or pipe in cp1252 would raise UnicodeEncodeError on them."""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        if enc != "utf8" and hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(errors="replace")
            except (ValueError, OSError):  # already detached / not reconfigurable
                pass


# ---------------------------------------------------------------- init
@_cmd(app, "init")
def init_cmd() -> None:
    """Create data directories and the database, and copy channels.example.yaml to channels.yaml if missing."""
    s = _settings()
    _engine(s)
    _ok(f"Database ready: {s.database_url}")
    _ok(f"Data directory: {s.data_dir}")
    if s.channels_file.exists():
        typer.echo(f"Channels file exists: {s.channels_file}")
    else:
        example = PROJECT_ROOT / "config" / "channels.example.yaml"
        if not example.exists():
            _fail(f"{example} is missing; cannot create {s.channels_file}")
        s.channels_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(example, s.channels_file)
        _ok(f"Created {s.channels_file} from the example. Edit it, then run `ytagent channels sync`.")
    typer.echo("Next: edit channels.yaml -> `ytagent channels sync` -> `ytagent youtube auth <channel>`.")


# ---------------------------------------------------------------- channels
@_cmd(channels_app, "sync")
def channels_sync() -> None:
    """Copy channels.yaml (incl. protected caps and kids/niche flags) into the database. Human-only, audited."""
    from ytagent.channels import sync_channels
    from ytagent.config import load_channels

    s = _settings()
    configs = load_channels(s.channels_file)
    with _session(s) as sess:
        res = sync_channels(sess, configs, _actor(s))
    for key in res.created:
        _ok(f"created {key}")
    for key, changes in res.updated.items():
        _ok(f"updated {key}: " + ", ".join(f"{c} {old!r} -> {new!r}" for c, (old, new) in changes.items()))
    for key in res.unchanged:
        typer.echo(f"unchanged {key}")
    for w in res.warnings:
        _warn(f"warning: {w}")


@_cmd(channels_app, "list")
def channels_list() -> None:
    """List channels in the database with their effective daily caps and protected flags."""
    from ytagent.db.models import Channel
    from ytagent.guardrails import effective_caps

    s = _settings()
    with _session(s) as sess:
        rows = sess.scalars(select(Channel).order_by(Channel.key)).all()
        if not rows:
            _warn("No channels. Edit channels.yaml and run `ytagent channels sync`.")
            return
        for ch in rows:
            long_cap, short_cap = effective_caps(ch)
            flags = [n for n, on in (("kids", ch.made_for_kids), ("health", ch.health_niche),
                                     ("war", ch.war_niche)) if on]
            typer.echo(
                f"{ch.key:<16} {ch.name:<28} tz={ch.timezone:<20} youtube={ch.youtube_channel_id or '-':<26} "
                f"facebook={ch.facebook_page_id or '-':<18} caps long={long_cap}/day shorts={short_cap}/day "
                f"flags={','.join(flags) or '-'}"
            )


# ---------------------------------------------------------------- youtube
@_cmd(youtube_app, "auth")
def youtube_auth(
    channel: str = typer.Argument(..., help="Channel key from channels.yaml."),
    port: int = typer.Option(0, help="Local redirect port (0 = any free port)."),
    no_browser: bool = typer.Option(False, "--no-browser", help="Print the URL instead of opening a browser."),
) -> None:
    """Authorise YouTube for a channel (pick the channel's Brand Account on the consent screen)."""
    from ytagent import factories
    from ytagent.config import get_channel_config
    from ytagent.platforms.youtube import authorize, whoami

    s = _settings()
    cfg = get_channel_config(channel, s.channels_file)
    store = factories.secret_store(s)
    with _session(s) as sess:
        creds = authorize(channel, expected_channel_id=cfg.youtube_channel_id,
                          client_secrets_file=s.google_client_secrets_file, store=store, port=port,
                          open_browser=not no_browser, session=sess, actor=_actor(s))
        if cfg.youtube_channel_id:
            factories.quota_tracker(sess, s).spend("channels.list")
            _ok(f"Authorised {channel} ({cfg.youtube_channel_id}). Token stored in the {s.secrets_backend} store.")
            return
        tracker = factories.quota_tracker(sess, s)
        tracker.charge("channels.list")
        info = whoami(creds)
    _ok(f"Authorised {channel}: {info['title']} ({info['channel_id']}).")
    _warn(f"Set youtube_channel_id: {info['channel_id']} for {channel} in channels.yaml and run "
          "`ytagent channels sync`, so later auth runs refuse the wrong Brand Account.")


@_cmd(youtube_app, "whoami")
def youtube_whoami(channel: str = typer.Argument(..., help="Channel key.")) -> None:
    """Show which YouTube channel the stored token belongs to (1 quota unit)."""
    from ytagent import factories
    from ytagent.config import get_channel_config
    from ytagent.platforms.youtube import whoami

    s = _settings()
    cfg = get_channel_config(channel, s.channels_file)
    creds = factories.youtube_credentials(channel, s)
    with _session(s) as sess:
        factories.quota_tracker(sess, s).charge("channels.list")
        info = whoami(creds)
    typer.echo(f"{channel}: {info['title']} ({info['channel_id']}) {info.get('custom_url') or ''}".rstrip())
    if cfg.youtube_channel_id and cfg.youtube_channel_id != info["channel_id"]:
        _fail(f"Token is for {info['channel_id']} but channels.yaml says {cfg.youtube_channel_id}; "
              f"run `ytagent youtube auth {channel}` and pick the right Brand Account.")


@_cmd(youtube_app, "quota")
def youtube_quota() -> None:
    """Show today's YouTube Data API unit spend (quota resets at midnight Pacific)."""
    from ytagent import factories

    s = _settings()
    with _session(s) as sess:
        tracker = factories.quota_tracker(sess, s)
        day = tracker.today()
        used, remaining = tracker.used_today(), tracker.remaining()
        own = [(b, tracker.used_today(b), tracker.limit_for(b)) for b in tracker.buckets]
        rows = sess.execute(
            select(QuotaUsage.operation, func.count(), func.sum(QuotaUsage.units))
            .where(QuotaUsage.day_pt == day, QuotaUsage.api == tracker.api)
            .group_by(QuotaUsage.operation).order_by(func.sum(QuotaUsage.units).desc())
        ).all()
    typer.echo(f"Pacific day {day}: {used} of {tracker.daily_limit} units used, {remaining} remaining.")
    for bucket, b_used, b_limit in own:
        typer.echo(f"  own bucket {bucket}: {b_used} of {b_limit} calls used")
    for op, calls, units in rows:
        typer.echo(f"  {op:<24} {calls:>5} calls {int(units or 0):>7} units")
    if not s.youtube_api_audited:
        _warn("API project not audited yet: uploads use the manual fallback (`ytagent publish export`).")


# ---------------------------------------------------------------- facebook
@_cmd(facebook_app, "set-token")
def facebook_set_token(
    page_id: str = typer.Argument(..., help="Numeric Facebook Page id."),
    token: str = typer.Option(..., prompt="Page access token", hide_input=True,
                              help="Page access token (prompted, hidden)."),
    verify: bool = typer.Option(True, "--verify/--no-verify", help="Check the token against the Graph API first."),
) -> None:
    """Store a Page access token in the secret store (never in files or the database)."""
    from ytagent import factories
    from ytagent.db.models import Channel
    from ytagent.platforms.facebook import GraphClient

    s = _settings()
    token = token.strip()
    if not token:
        raise ValueError("empty token")
    page_name = None
    if verify:
        client = GraphClient(page_id, token, version=s.meta_graph_version, app_secret=s.meta_app_secret)
        try:
            info = client.get(f"/{page_id}", fields="id,name")
        finally:
            client.close()
        page_name = info.get("name")
    factories.secret_store(s).set(GraphClient.secret_name(page_id), token)
    with _session(s) as sess:
        audit.record(sess, _actor(s), "facebook.token_set", "facebook_page", page_id, verified=verify,
                     page_name=page_name)
        linked = sess.scalars(select(Channel.key).where(Channel.facebook_page_id == page_id)).all()
    _ok(f"Stored Page token for {page_id}{f' ({page_name})' if page_name else ''} in the {s.secrets_backend} store.")
    if not linked:
        _warn("No channel has this facebook_page_id yet: add it to channels.yaml and run `ytagent channels sync`.")


# ---------------------------------------------------------------- analytics
@_cmd(analytics_app, "sync")
def analytics_sync(
    channel: ChannelsOpt = None,
    days: int = typer.Option(None, "--days", min=1, max=365, help="Days to sync (default 28)."),
) -> None:
    """Sync videos and daily metrics from YouTube Analytics and Facebook Page insights."""
    from ytagent import orchestrator

    s = _settings()
    outcomes = orchestrator.sync_analytics(_session_factory(s), s, channel_keys=channel or None, days=days,
                                           actor=_actor(s))
    if not outcomes:
        _warn("No channels to sync. Run `ytagent channels sync` first.")
        return

    def describe(o: Any) -> str:
        r = o.result
        if r is None:
            return "nothing to sync"
        return (f"{r.start}..{r.end}: {r.videos_created} new videos, {r.videos_updated} updated, "
                f"{r.metric_rows_upserted} metric rows, {r.channel_rows_upserted} channel rows")

    if _print_outcomes(outcomes, describe):
        raise typer.Exit(1)


@_cmd(analytics_app, "import-facebook-csv")
def analytics_import_facebook_csv(
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, resolve_path=True,
                                help="Professional Dashboard earnings export (CSV).")],
    channel: str = typer.Option(..., "--channel", "-c"),
    dayfirst: bool = typer.Option(False, "--dayfirst", help="Dates are D/M/Y instead of M/D/Y."),
) -> None:
    """Import Facebook earnings from a Professional Dashboard CSV (re-importing the same file is idempotent)."""
    from ytagent.platforms.facebook import import_earnings_csv

    s = _settings()
    with _session(s) as sess:
        ch = _channel(sess, channel)
        if not ch.facebook_page_id:
            _warn(f"{channel} has no facebook_page_id configured; importing anyway.")
        res = import_earnings_csv(sess, ch, file, _actor(s), dayfirst=dayfirst)
    _ok(f"Imported {res.rows} rows: {res.matched_videos} matched to videos, {res.channel_rows} page-level days, "
        f"{res.skipped} skipped.")
    for w in res.warnings:
        _warn(f"warning: {w}")


# ---------------------------------------------------------------- costs / policy events
@_cmd(cost_app, "add")
def cost_add(
    category: Annotated[CostCategory, typer.Option("--category", case_sensitive=False)],
    amount: float = typer.Option(..., "--amount", help="Amount in USD."),
    description: str = typer.Option(..., "--description", "-d"),
    day: str = typer.Option(None, "--day", help="YYYY-MM-DD (default today)."),
    channel: str = typer.Option(None, "--channel", "-c", help="Channel key; omit for a shared cost."),
    ref: str = typer.Option(None, "--ref", help="Invoice / request id (makes the entry idempotent)."),
) -> None:
    """Record a cost (tools, API, GPU, voice, server ...)."""
    from ytagent.analytics.ledger import record_cost

    s = _settings()
    with _session(s) as sess:
        ch = _channel(sess, channel) if channel else None
        entry = record_cost(sess, _parse_date(day, date.today()), category, amount, description, ch, ref,
                            actor=_actor(s))
        _ok(f"Recorded cost #{entry.id}: ${entry.amount_usd:.2f} {entry.category.value} on {entry.day} "
            f"({channel or 'shared'}).")


@_cmd(policy_event_app, "add")
def policy_event_add(
    channel: str = typer.Option(..., "--channel", "-c"),
    kind: str = typer.Option(..., "--kind", help="claim | strike | policy_warning | monetisation_change"),
    note: str = typer.Option("", "--note", help="What happened (claimant, policy, action taken)."),
    detail: Annotated[list[str] | None, typer.Option("--detail", help="Extra key=value (repeatable).")] = None,
    video: int = typer.Option(None, "--video", help="Video id this concerns."),
    platform: Annotated[Platform | None, typer.Option("--platform", case_sensitive=False)] = None,
    on: str = typer.Option(None, "--date", help="YYYY-MM-DD it happened (default today)."),
) -> None:
    """Log a copyright claim, strike, policy warning or monetisation change."""
    from ytagent.analytics.ledger import record_policy_event

    if kind not in POLICY_KINDS:
        raise ValueError(f"--kind must be one of {', '.join(POLICY_KINDS)}")
    details: dict[str, Any] = {"note": note} if note else {}
    for item in detail or []:
        if "=" not in item:
            raise ValueError(f"--detail needs key=value, got {item!r}")
        k, v = item.split("=", 1)
        details[k.strip()] = v.strip()
    s = _settings()
    with _session(s) as sess:
        ch = _channel(sess, channel)
        v = _video(sess, video) if video else None
        entry = record_policy_event(sess, ch, kind, details, _actor(s), occurred_at=_parse_date(on, date.today()),
                                    video=v, platform=platform)
        _ok(f"Logged {kind} for {channel} (audit #{entry.id}).")
    if kind == "strike":
        _warn("Strike recorded. Three strikes terminate a channel: review the video, the permission records and "
              "the guardrails before the next upload.")


# ---------------------------------------------------------------- reports
@_cmd(report_app, "weekly")
def report_weekly(
    channel: ChannelsOpt = None,
    week_end: str = typer.Option(None, "--week-end", help="Last day of the week, YYYY-MM-DD (default 2 days ago)."),
) -> None:
    """Weekly KPI report per channel (written to data/reports)."""
    from ytagent import orchestrator
    from ytagent.analytics.reports import render_markdown

    s = _settings()
    end = _parse_date(week_end, orchestrator.default_week_end())
    outcomes = orchestrator.weekly_reports(_session_factory(s), s, channel_keys=channel or None, week_end=end)
    if not outcomes:
        _warn("No channels. Run `ytagent channels sync` first.")
        return
    failures = 0
    for o in outcomes:
        if not o.ok:
            failures += 1
            typer.secho(f"{o.channel_key}: FAILED - {o.error}", fg=typer.colors.RED)
            continue
        typer.echo(render_markdown(o.result))
        _ok(f"Written to {o.path}")
    if failures:
        raise typer.Exit(1)


@_cmd(report_app, "monthly")
def report_monthly(
    year: int = typer.Option(None, "--year"),
    month: int = typer.Option(None, "--month", min=1, max=12),
    channel: str = typer.Option(None, "--channel", "-c", help="One channel (default: all channels + shared costs)."),
) -> None:
    """Monthly net revenue (payouts - costs) against the previous month. Default: last complete month."""
    from ytagent.analytics.reports import monthly_net_revenue, render_markdown, write_report

    s = _settings()
    if year is None or month is None:
        last = date.today().replace(day=1) - timedelta(days=1)
        year, month = year or last.year, month or last.month
    with _session(s) as sess:
        ch = _channel(sess, channel) if channel else None
        report = monthly_net_revenue(sess, year, month, ch)
    path = write_report(report, s.data_dir / "reports")
    typer.echo(render_markdown(report))
    _ok(f"Written to {path}")


# ---------------------------------------------------------------- research
@_cmd(research_app, "run")
def research_run(
    channel: ChannelsOpt = None,
    max_topics: int = typer.Option(15, "--max-topics", min=1, max=50),
) -> None:
    """Collect trend signals and build this week's ranked topic backlog (uses the Claude API)."""
    from ytagent import orchestrator

    s = _settings()
    outcomes = orchestrator.run_research(_session_factory(s), s, channel_keys=channel or None,
                                         max_topics=max_topics)
    if not outcomes:
        _warn("No channels. Run `ytagent channels sync` first.")
        return

    def describe(o: Any) -> str:
        r = o.result
        lines = [f"{r.iso_week}: {len(r.topics)} new topics from {r.signal_count} signals "
                 f"({r.skipped_duplicates} duplicates skipped)"]
        lines += [f"    {t.score:.2f}  [{t.risk_level.value}]  {t.title}" for t in r.topics]
        return "\n".join(lines)

    if _print_outcomes(outcomes, describe):
        raise typer.Exit(1)


@_cmd(research_app, "backlog")
def research_backlog(
    channel: str = typer.Option(..., "--channel", "-c"),
    week: str = typer.Option(None, "--week", help="ISO week like 2026-W48 (default: this week)."),
) -> None:
    """Show a channel's ranked backlog for a week. Low-ad-value and risky topics are marked, never hidden."""
    from ytagent.db.models import utcnow
    from ytagent.research.backlog import iso_week_label, week_topics

    s = _settings()
    label = week or iso_week_label(utcnow())
    with _session(s) as sess:
        topics = week_topics(sess, _channel(sess, channel), label)
        if not topics:
            _warn(f"No topics for {channel} in {label}. Run `ytagent research run -c {channel}`.")
            return
        typer.echo(f"{channel} backlog {label}:")
        for t in topics:
            typer.echo(f"  #{t.id:<5} {t.score:.2f} [{t.risk_level.value:<6}] {t.title}")
            if t.angle:
                typer.echo(f"         angle: {t.angle}")
            if t.risk_notes:
                _warn(f"         risk: {t.risk_notes}")


@_cmd(research_app, "url")
def research_url(
    url: str = typer.Argument(..., help="A YouTube video URL."),
    channel: str = typer.Option(None, "--channel", "-c", help="Channel whose persona/niche shapes the brief."),
    save: bool = typer.Option(False, "--save", help="Save the brief as a backlog topic (needs --channel)."),
) -> None:
    """Analyse a public YouTube video (metadata + comments, never downloaded) and draft an original brief."""
    from ytagent import factories
    from ytagent.config import load_channels
    from ytagent.llm import bind_usage_session
    from ytagent.research.url_analyzer import analyze_url, save_as_topic

    if save and not channel:
        raise ValueError("--save needs --channel")
    s = _settings()
    try:
        configs = load_channels(s.channels_file)
    except FileNotFoundError:
        configs = []
    cfg = next((c for c in configs if c.key == channel), None) if channel else None
    if channel and cfg is None:
        raise KeyError(f"channel {channel!r} not in channels.yaml")
    with _session(s) as sess:
        ch = _channel(sess, channel) if channel else None
        public = factories.public_source(sess, s, channel=ch)
        if public is None:
            _fail("No YouTube data access: set YTAGENT_YOUTUBE_API_KEY or run `ytagent youtube auth <channel>`.")
        llm = factories.llm(s, channel_id=ch.id if ch else None)
        with bind_usage_session(sess):  # cost rows join this transaction (quota rows already hold the lock)
            analysis = analyze_url(sess, url, public, llm, channel_cfg=cfg, channel_configs=configs)
        typer.echo(analysis.brief_markdown())
        m = analysis.metrics()
        typer.echo("Metrics: " + ", ".join(f"{k}={v}" for k, v in m.items() if v is not None))
        if analysis.clipping_eligible:
            _ok(f"Clipping allowed: {analysis.clipping_reason}")
        else:
            typer.echo(f"Clipping not allowed: {analysis.clipping_reason}")
        for w in analysis.warnings:
            _warn(f"warning: {w}")
        if save and ch is not None:
            topic = save_as_topic(sess, analysis, ch, cfg)
            _ok(f"Saved as topic #{topic.id} in {channel}'s backlog.")


# ---------------------------------------------------------------- videos
@_cmd(video_app, "add")
def video_add(
    fmt: Annotated[VideoFormat, typer.Option("--format", case_sensitive=False, help="long or short.")],
    file: Annotated[Path, typer.Argument(exists=True, dir_okay=False, resolve_path=True, help="Rendered video file.")],
    channel: str = typer.Option(..., "--channel", "-c"),
    title: str = typer.Option(..., "--title"),
    synthetic: bool = typer.Option(..., "--synthetic/--no-synthetic",
                                   help="Contains realistic AI visuals or voice (YouTube disclosure). Required."),
    mfk: bool = typer.Option(..., "--mfk/--no-mfk", help="Made for Kids. Required."),
    description_file: Annotated[Path | None, typer.Option("--description-file", exists=True, dir_okay=False)] = None,
    description: str = typer.Option("", "--description", help="Inline description (or use --description-file)."),
    thumbnail: Annotated[list[Path] | None, typer.Option("--thumbnail", exists=True, dir_okay=False, resolve_path=True,
                                         help="Thumbnail variant (repeatable).")] = None,
    captions: Annotated[Path | None, typer.Option("--captions", exists=True, dir_okay=False, resolve_path=True,
                                  help="SRT subtitles.")] = None,
    tag: Annotated[list[str] | None, typer.Option("--tag", help="Tag (repeatable).")] = None,
    playlist: str = typer.Option(None, "--playlist", help="YouTube playlist id for the series."),
    language: str = typer.Option(None, "--language", help="Default: the channel's language."),
    category: str = typer.Option(None, "--category", help="YouTube category id. Default: the channel's."),
    duration: float = typer.Option(None, "--duration", min=0, help="Length in seconds (Shorts must be <= 180)."),
    health: bool = typer.Option(False, "--health", help="Health topic: authoritative sources + reviewer sign-off."),
    war: bool = typer.Option(False, "--war", help="War topic: two named news sources, no AI-realistic footage."),
    third_party: bool = typer.Option(False, "--third-party", help="Uses third-party footage/music (needs a "
                                     "permission record)."),
    topic: int = typer.Option(None, "--topic", help="Backlog topic id this video is made from."),
    parent: int = typer.Option(None, "--parent", help="For a Short: id of its long video."),
) -> None:
    """Register a hand-made (or agent-assisted) video as a DRAFT. Disclosure decisions are explicit and required."""
    from ytagent.config import load_channels
    from ytagent.guardrails import assert_actor_may_modify, check_content

    s = _settings()
    actor = _actor(s)
    for setting in ("made_for_kids", "contains_synthetic_media"):
        assert_actor_may_modify(actor, setting)
    if description_file is not None:
        description = description_file.read_text(encoding="utf-8")
    try:
        cfg = next((c for c in load_channels(s.channels_file) if c.key == channel), None)
    except FileNotFoundError:
        cfg = None
    with _session(s) as sess:
        ch = _channel(sess, channel)
        if topic is not None and sess.get(Topic, topic) is None:
            raise LookupError(f"topic {topic} not found")
        if parent is not None:
            parent_video = _video(sess, parent)
            if parent_video.channel_id != ch.id:
                raise ValueError(f"parent video {parent} belongs to another channel")
        v = Video(
            channel=ch, format=fmt, status=VideoStatus.DRAFT, title=title.strip(), description=description,
            tags=list(tag or []), language=language or (cfg.language if cfg else "en"),
            category_id=category or (cfg.youtube_category_id if cfg else "28"), playlist_id=playlist,
            duration_s=duration, file_path=str(file), caption_path=str(captions) if captions else None,
            thumbnail_paths=[str(p) for p in (thumbnail or [])], made_for_kids=mfk, contains_synthetic_media=synthetic,
            uses_third_party_media=third_party, is_health=health, is_war=war, topic_id=topic,
            parent_video_id=parent,
        )
        sess.add(v)
        sess.flush()
        audit.record(sess, actor, "video.registered", "video", v.id, channel=channel, format=fmt.value,
                     file=str(file), made_for_kids=mfk, contains_synthetic_media=synthetic, is_health=health,
                     is_war=war, uses_third_party_media=third_party)
        problems = check_content(v)
        _ok(f"Registered video #{v.id} ({fmt.value}) on {channel} as DRAFT.")
        if problems:
            _warn("Fix before `ytagent video submit`:")
            for p in problems:
                _warn(f"  - {p}")
        else:
            typer.echo(f"Ready to submit: ytagent video submit {v.id}")


@_cmd(video_app, "cite")
def video_cite(
    kind: Annotated[CitationKind, typer.Option("--kind", case_sensitive=False)],
    video_id: int = typer.Argument(...),
    url: str = typer.Argument(..., help="Source URL (also list it in the description)."),
    publisher: str = typer.Option(..., "--publisher", help="Named outlet / authority, e.g. 'WHO', 'Reuters'."),
    title: str = typer.Option("", "--title"),
) -> None:
    """Attach a source citation (health: authority/peer-reviewed; war: two independent named news outlets)."""
    from ytagent.pipeline import states

    if not url.lower().startswith(("http://", "https://")):
        raise ValueError("citation URL must start with http:// or https://")
    s = _settings()
    with _session(s) as sess:
        v = _video(sess, video_id)
        if v.status not in EDITABLE_STATES:
            raise ValueError(f"video {video_id} is {v.status.value}; sources can only change before approval")
        c = SourceCitation(video=v, url=url, kind=kind, publisher=publisher.strip(), title=title)
        sess.add(c)
        sess.flush()
        audit.record(sess, _actor(s), "video.citation_added", "video", v.id, url=url, kind=kind.value,
                     publisher=publisher)
        _ok(f"Citation #{c.id} added to video #{v.id}.")
        if (v.is_health or v.channel.health_niche) and states.clear_reviewer_signoff(
                sess, v, _actor(s), reason="sources changed after the reviewer signed off"):
            _warn("The health reviewer's sign-off was cleared (sources changed); they must sign off again.")
        if url not in (v.description or ""):
            _warn("Remember to list this source link in the description.")


@_cmd(video_app, "permission")
def video_permission(
    ptype: Annotated[PermissionType, typer.Option("--type", case_sensitive=False)],
    video_id: int = typer.Argument(...),
    source_url: str = typer.Option(..., "--source-url", help="Where the clip/music comes from."),
    owner: str = typer.Option("", "--owner", help="Rights holder."),
    evidence: str = typer.Option("", "--evidence", help="Email text, file path or programme URL."),
    license_url: str = typer.Option(None, "--license-url"),
    attribution: str = typer.Option(None, "--attribution", help="Required for CC BY."),
    granted: str = typer.Option(None, "--granted", help="YYYY-MM-DD"),
    expires: str = typer.Option(None, "--expires", help="YYYY-MM-DD"),
) -> None:
    """Store proof of the right to use third-party footage or music (shown if a claim arrives)."""
    s = _settings()
    if ptype == PermissionType.CC_BY and not (attribution or "").strip():
        raise ValueError("CC BY needs --attribution text")
    with _session(s) as sess:
        v = _video(sess, video_id)
        p = PermissionRecord(
            video=v, source_url=source_url, source_owner=owner, permission_type=ptype, evidence=evidence,
            license_url=license_url, attribution_text=attribution,
            granted_at=datetime.combine(_parse_date(granted), datetime.min.time()) if granted else None,
            expires_at=datetime.combine(_parse_date(expires), datetime.min.time()) if expires else None,
        )
        sess.add(p)
        sess.flush()
        audit.record(sess, _actor(s), "video.permission_added", "video", v.id, permission_id=p.id,
                     source_url=source_url, permission_type=ptype.value, expires=expires)
        _ok(f"Permission record #{p.id} stored for video #{v.id}.")


@_cmd(video_app, "submit")
def video_submit(video_id: int = typer.Argument(...)) -> None:
    """Send a draft to the approval queue (content checks must pass first)."""
    from ytagent.pipeline import states

    s = _settings()
    with _session(s) as sess:
        v = _video(sess, video_id)
        states.transition(sess, v, VideoStatus.READY_FOR_REVIEW, _actor(s), reason="submitted from CLI")
    _ok(f"Video #{video_id} is ready for review. Approve it in the dashboard: `ytagent approve serve`.")


@_cmd(video_app, "signoff")
def video_signoff(
    video_id: int = typer.Argument(...),
    reviewer: str = typer.Option(..., "--reviewer", help="Name of the qualified health reviewer."),
    note: str = typer.Option("", "--note"),
) -> None:
    """Record the qualified reviewer's sign-off on a health video (recorded as that human)."""
    from ytagent.pipeline import states

    s = _settings()
    with _session(s) as sess:
        v = _video(sess, video_id)
        if v.status not in EDITABLE_STATES:
            raise ValueError(f"video {video_id} is {v.status.value}; sign off before approval")
        states.reviewer_signoff(sess, v, audit.human(reviewer), note=note)
    _ok(f"Reviewer sign-off by {reviewer} recorded on video #{video_id}.")


@_cmd(video_app, "list")
def video_list(
    status: Annotated[VideoStatus | None, typer.Option("--status", case_sensitive=False)] = None,
    channel: str = typer.Option(None, "--channel", "-c"),
) -> None:
    """List videos (newest first)."""
    s = _settings()
    with _session(s) as sess:
        q = select(Video).order_by(Video.id.desc())
        if status is not None:
            q = q.where(Video.status == status)
        if channel:
            q = q.where(Video.channel_id == _channel(sess, channel).id)
        rows = sess.scalars(q).all()
        if not rows:
            typer.echo("No videos.")
            return
        for v in rows:
            when = _local(v.scheduled_publish_at, v.channel.timezone) if v.scheduled_publish_at else ""
            typer.echo(f"#{v.id:<5} {v.channel.key:<14} {v.format.value:<5} {v.status.value:<18} {v.title}"
                       + (f"  [{when}]" if when else ""))


@_cmd(video_app, "show")
def video_show(video_id: int = typer.Argument(...)) -> None:
    """Show a video's state, compliance flags and what still blocks it."""
    from ytagent.guardrails import check_content, check_publishable, latest_decision

    s = _settings()
    with _session(s) as sess:
        v = _video(sess, video_id)
        d = latest_decision(v)
        typer.echo(f"#{v.id} {v.title}")
        typer.echo(f"  channel={v.channel.key} format={v.format.value} status={v.status.value}")
        typer.echo(f"  made_for_kids={v.made_for_kids} synthetic_media={v.contains_synthetic_media} "
                   f"health={v.is_health} war={v.is_war} third_party={v.uses_third_party_media}")
        typer.echo(f"  approval={d.decision.value + ' by ' + d.decided_by if d else 'none'} "
                   f"copyright_check={v.copyright_check_passed} youtube={v.youtube_video_id or '-'} "
                   f"facebook={v.facebook_video_id or '-'}")
        typer.echo(f"  scheduled={_local(v.scheduled_publish_at, v.channel.timezone)} "
                   f"citations={len(v.citations)} permissions={len(v.permissions)}")
        problems = check_content(v) if v.status in EDITABLE_STATES else check_publishable(sess, v, Platform.YOUTUBE)
        if problems:
            _warn("Still blocking:")
            for p in problems:
                _warn(f"  - {p}")
        else:
            _ok("No guardrail problems.")


# ---------------------------------------------------------------- approval dashboard
@_cmd(approve_app, "serve")
def approve_serve(
    host: str = typer.Option(None, "--host", help="Default: settings.dashboard_host (127.0.0.1)."),
    port: int = typer.Option(None, "--port", help="Default: settings.dashboard_port."),
) -> None:
    """Run the approval dashboard (the only place a video is approved)."""
    from ytagent import factories
    from ytagent.approval.web import serve

    s = _settings()
    typer.echo(f"Approval queue on http://{host or s.dashboard_host}:{port or s.dashboard_port}/ (Ctrl+C to stop)")
    serve(s, _session_factory(s), factories.publisher_factory(s), host=host, port=port)


# ---------------------------------------------------------------- publishing
@_cmd(publish_app, "upload")
def publish_upload(video_id: int = typer.Argument(...)) -> None:
    """Upload an APPROVED video to YouTube as private (needs the passed API audit; else use `publish export`)."""
    from ytagent import factories

    s = _settings()
    with _session(s) as sess:
        v = _video(sess, video_id)
        res = factories.build_publisher(sess, s, actor=_actor(s)).upload_private(v)
    _ok(f"Uploaded video #{video_id} privately as {res.platform_video_id}.")
    for w in (res.raw or {}).get("warnings", []):
        _warn(f"warning: {w}")
    typer.echo("Next: wait for YouTube Studio's Checks, then `ytagent publish confirm-copyright "
               f"{video_id} --passed` and `ytagent publish schedule {video_id}`.")


@_cmd(publish_app, "export")
def publish_export(
    video_id: int = typer.Argument(...),
    out: Annotated[Path | None, typer.Option("--out", help="Parent folder (default data/exports).")] = None,
    copy_media: bool = typer.Option(True, "--copy-media/--no-copy-media", help="Copy the video file into the "
                                    "package."),
) -> None:
    """Write the manual-upload package for an APPROVED video (fallback while the API audit is pending)."""
    from ytagent.publishing.manual_export import export_manual_package

    s = _settings()
    out_dir = out or (s.data_dir / "exports")
    out_dir.mkdir(parents=True, exist_ok=True)
    with _session(s) as sess:
        v = _video(sess, video_id)
        pkg = export_manual_package(sess, v, out_dir, _actor(s), copy_media=copy_media,
                                    channels_file=s.channels_file)
    _ok(f"Package written to {pkg}")
    typer.echo(f"Follow {pkg / 'CHECKLIST.md'}: upload as Private in YouTube Studio, then "
               f"`ytagent publish record-manual {video_id} <youtube_id>`.")


@_cmd(publish_app, "record-manual")
def publish_record_manual(
    video_id: int = typer.Argument(...),
    youtube_id: str = typer.Argument(..., help="The 11-character id (or URL) of the video you uploaded."),
) -> None:
    """Record the YouTube id of a video you uploaded by hand as Private."""
    from ytagent.publishing.manual_export import record_manual_upload

    s = _settings()
    with _session(s) as sess:
        job = record_manual_upload(sess, _video(sess, video_id), youtube_id, _actor(s))
    _ok(f"Recorded YouTube id {job.platform_video_id} for video #{video_id}.")
    typer.echo(f"Next: when Studio's Checks finish, `ytagent publish confirm-copyright {video_id} --passed`.")


@_cmd(publish_app, "confirm-copyright")
def publish_confirm_copyright(
    video_id: int = typer.Argument(...),
    passed: bool = typer.Option(..., "--passed/--failed", help="Result of YouTube Studio's copyright Checks."),
    note: str = typer.Option("", "--note"),
) -> None:
    """Record the result of YouTube Studio's copyright check for the private upload (required to schedule)."""
    from ytagent.pipeline import states

    s = _settings()
    with _session(s) as sess:
        states.confirm_copyright_check(sess, _video(sess, video_id), _actor(s), passed, note=note)
    if passed:
        _ok(f"Copyright check recorded as passed for video #{video_id}.")
    else:
        _warn(f"Copyright check recorded as FAILED for video #{video_id}; it cannot be scheduled.")


@_cmd(publish_app, "manual-schedule")
def publish_manual_schedule(
    video_id: int = typer.Argument(...),
    at: str = typer.Option(..., "--at", help="Publish time, ISO (no offset = channel local time)."),
) -> None:
    """Record the publish time you are about to set by hand in YouTube Studio (runs the full publish gate)."""
    from ytagent.publishing.manual_export import record_manual_schedule

    s = _settings()
    with _session(s) as sess:
        v = _video(sess, video_id)
        tz = v.channel.timezone or "UTC"
        when = _parse_when(at, tz)
        record_manual_schedule(sess, v, when, _actor(s))
        has_fb = bool(v.channel.facebook_page_id)
    _ok(f"Recorded. Now set Visibility -> Schedule in YouTube Studio to exactly {_local(when, tz)}.")
    if has_fb:
        typer.echo(f"Then schedule Facebook at the same time: `ytagent publish schedule {video_id} "
                   "--platform facebook`.")


@_cmd(publish_app, "schedule")
def publish_schedule(
    video_id: int = typer.Argument(...),
    at: str = typer.Option(None, "--at", help="ISO time (no offset = channel local). Default: next free slot."),
    platform: Annotated[list[Platform] | None, typer.Option("--platform", case_sensitive=False,
                                            help="youtube / facebook (repeatable). Default: all the channel's.")] = None,
) -> None:
    """Schedule a privately-uploaded, copyright-checked video to go public on every platform at one time."""
    from ytagent import factories
    from ytagent.publishing.publisher import ApiNotAudited, get_or_create_job

    s = _settings()
    with _session(s) as sess:
        v = _video(sess, video_id)
        publisher = factories.build_publisher(sess, s, actor=_actor(s))
        targets = list(platform) if platform else list(publisher.default_platforms(v))
        if not s.youtube_api_audited and Platform.YOUTUBE in targets:
            yt_job = get_or_create_job(sess, v, Platform.YOUTUBE)
            if yt_job.status in (PublishStatus.MANUAL, PublishStatus.SCHEDULED, PublishStatus.PUBLISHED):
                targets = [p for p in targets if p != Platform.YOUTUBE]  # YouTube's time was set by hand
            else:
                raise ApiNotAudited(
                    "The YouTube API project is not audited, so the API cannot set a public time. Set it by hand: "
                    f"`ytagent publish manual-schedule {video_id} --at <time>`"
                    + (f", then `ytagent publish schedule {video_id} --platform facebook`."
                       if Platform.FACEBOOK in targets else ".")
                )
            if not targets:
                _ok(f"Video #{video_id} is already scheduled on YouTube by hand; nothing else to schedule.")
                return
        when = _parse_when(at, v.channel.timezone or "UTC") if at else None
        res = publisher.schedule(v, platforms=targets, publish_at=when)
        summary, ok = res.summary(), res.ok
    (_ok if ok else _warn)(summary)
    if not ok:
        raise typer.Exit(1)


@_cmd(publish_app, "refresh")
def publish_refresh() -> None:
    """Check scheduled videos on each platform and mark the public ones PUBLISHED."""
    from ytagent import orchestrator

    s = _settings()
    results = orchestrator.refresh_publishing(_session_factory(s), s, actor=_actor(s))
    if not results:
        typer.echo("No scheduled videos.")
        return
    for r in results:
        status = ", ".join(f"{k}={v}" for k, v in r.platform_status.items()) or "no status"
        line = f"video #{r.video_id}: {'PUBLISHED' if r.published else 'scheduled'} ({status})"
        (_ok if r.published else typer.echo)(line)
        for k, e in r.errors.items():
            _warn(f"  {k}: {e}")


# ---------------------------------------------------------------- policy watch
@_cmd(policy_app, "check")
def policy_check() -> None:
    """Snapshot the YouTube / Meta policy pages and flag changes since the last check."""
    from ytagent import orchestrator

    s = _settings()
    result, path = orchestrator.policy_check(_session_factory(s), s, actor=_actor(s))
    for p in result.changed:
        _warn(f"CHANGED: {p.page.title} - {p.page.url}")
    for p in result.new:
        typer.echo(f"baseline: {p.page.title}")
    for p in result.failed:
        typer.secho(f"could not check: {p.page.title} ({p.error})", fg=typer.colors.RED)
    typer.echo(f"{len(result.changed)} changed, {len(result.unchanged)} unchanged, {len(result.new)} new, "
               f"{len(result.failed)} failed. Report: {path}")


# ---------------------------------------------------------------- scheduler
@_cmd(scheduler_app, "run")
def scheduler_run() -> None:
    """Run the background jobs (daily sync, weekly research + KPI report, hourly publish refresh, monthly policy
    check). Jobs never approve, raise caps or change disclosure flags."""
    from ytagent import scheduler

    logging.getLogger().setLevel(logging.INFO)
    s = _settings()
    _engine(s)
    typer.echo("Scheduler running (Ctrl+C to stop).")
    scheduler.run(s)


if __name__ == "__main__":  # pragma: no cover
    app()
