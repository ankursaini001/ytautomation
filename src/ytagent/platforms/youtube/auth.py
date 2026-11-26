"""OAuth 2.0 for YouTube (installed-app flow) with tokens kept in the secret store.

One token per channel, stored as JSON under ``youtube_oauth_<channel_key>`` in :class:`ytagent.secrets.SecretStore`
(OS keychain by default), never in the repo.

Brand Accounts: the scope requires channels to be owned by a Brand Account. During ``authorize`` Google first asks
which Google account to use and then shows a channel/Brand Account picker on the consent screen - pick the Brand
Account that owns the channel, not your personal channel. ``authorize`` can verify the result against the
``youtube_channel_id`` configured for the channel and refuses to store a token for the wrong channel.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from google.auth.exceptions import RefreshError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

from ytagent.platforms.youtube._common import execute

log = logging.getLogger(__name__)

SCOPES: list[str] = [
    "https://www.googleapis.com/auth/youtube.upload",
    # captions, thumbnails, playlists, comment replies, videos.update
    "https://www.googleapis.com/auth/youtube.force-ssl",
    "https://www.googleapis.com/auth/yt-analytics.readonly",
    # estimatedRevenue / RPM (only returns data for monetised channels)
    "https://www.googleapis.com/auth/yt-analytics-monetary.readonly",
]

SECRET_PREFIX = "youtube_oauth_"


class NotAuthorizedError(RuntimeError):
    """No usable OAuth token for a channel; the human must run the interactive auth command."""


class WrongChannelError(RuntimeError):
    """The account authorised on the consent screen is not the channel configured in channels.yaml."""


def secret_name(channel_key: str) -> str:
    """Secret-store key holding the OAuth token JSON for ``channel_key``."""
    return f"{SECRET_PREFIX}{channel_key}"


def _store(store: Any | None) -> Any:
    if store is not None:
        return store
    from ytagent.secrets import SecretStore

    return SecretStore()


def _not_authorized(channel_key: str, why: str) -> NotAuthorizedError:
    return NotAuthorizedError(
        f"YouTube is not authorised for channel {channel_key!r}: {why}. "
        f"Run `ytagent youtube auth {channel_key}` and pick the channel's Brand Account on the consent screen."
    )


def save_credentials(channel_key: str, creds: Credentials, *, store: Any | None = None) -> None:
    """Persist ``creds`` (including the refresh token) in the secret store."""
    _store(store).set_json(secret_name(channel_key), json.loads(creds.to_json()))


def forget(channel_key: str, *, store: Any | None = None) -> None:
    """Delete the stored token for ``channel_key`` (does not revoke it at Google)."""
    _store(store).delete(secret_name(channel_key))


def build_youtube(creds: Credentials | None = None, *, developer_key: str | None = None) -> Any:
    """A ``youtube`` v3 googleapiclient resource for OAuth ``creds`` or a public-data API key."""
    from googleapiclient.discovery import build

    if creds is None and not developer_key:
        raise ValueError("build_youtube needs OAuth credentials or an API key")
    return build("youtube", "v3", credentials=creds, developerKey=developer_key, cache_discovery=False)


def build_youtube_analytics(creds: Credentials) -> Any:
    """A ``youtubeAnalytics`` v2 googleapiclient resource."""
    from googleapiclient.discovery import build

    return build("youtubeAnalytics", "v2", credentials=creds, cache_discovery=False)


def authorize(
    channel_key: str,
    *,
    expected_channel_id: str | None = None,
    client_secrets_file: Path | str | None = None,
    store: Any | None = None,
    flow_factory: Callable[[str, list[str]], Any] | None = None,
    youtube_factory: Callable[[Credentials], Any] | None = None,
    port: int = 0,
    open_browser: bool = True,
    session: Any | None = None,
    actor: str | None = None,
) -> Credentials:
    """Run the interactive OAuth consent flow for ``channel_key`` and store the resulting token.

    Opens a browser (local redirect on ``localhost:<port>``; 0 = any free port). On the consent screen, choose the
    Brand Account that owns the channel. ``access_type=offline`` + ``prompt=consent`` guarantee a refresh token.

    Args:
        channel_key: key from channels.yaml; names the secret.
        expected_channel_id: if given (usually ``ChannelConfig.youtube_channel_id``), the authorised channel must
            match or :class:`WrongChannelError` is raised and nothing is stored.
        client_secrets_file: OAuth client JSON ("Desktop app"); defaults to ``settings.google_client_secrets_file``.
        store: secret store (defaults to :class:`ytagent.secrets.SecretStore`).
        flow_factory: ``(client_secrets_path, scopes) -> flow`` (tests); defaults to
            ``InstalledAppFlow.from_client_secrets_file``.
        youtube_factory: builds the Data API resource used to verify the channel (tests).
        session / actor: when a session is given, an audit-log row ``youtube.authorized`` is written.

    Returns:
        The new credentials.
    """
    if client_secrets_file is None:
        from ytagent.config import get_settings

        client_secrets_file = get_settings().google_client_secrets_file
    path = Path(client_secrets_file)
    if flow_factory is None:
        if not path.exists():
            raise FileNotFoundError(
                f"OAuth client file {path} not found. In Google Cloud Console create an OAuth client of type "
                "'Desktop app' for a project with YouTube Data API v3 and YouTube Analytics API enabled, download "
                "the JSON and save it there (or set YTAGENT_GOOGLE_CLIENT_SECRETS_FILE)."
            )
        from google_auth_oauthlib.flow import InstalledAppFlow

        flow_factory = lambda p, scopes: InstalledAppFlow.from_client_secrets_file(p, scopes=scopes)  # noqa: E731

    flow = flow_factory(str(path), list(SCOPES))
    creds = flow.run_local_server(
        port=port,
        open_browser=open_browser,
        access_type="offline",
        prompt="consent",
        authorization_prompt_message=(
            "Open this URL to authorise YouTube for channel '" + channel_key + "'. "
            "Pick the Brand Account that owns the channel: {url}"
        ),
    )
    if not getattr(creds, "refresh_token", None):
        raise NotAuthorizedError(
            "Google returned no refresh token; remove the app's access at https://myaccount.google.com/permissions "
            f"and run `ytagent youtube auth {channel_key}` again."
        )

    granted = set(getattr(creds, "granted_scopes", None) or getattr(creds, "scopes", None) or [])
    missing = [s for s in SCOPES if granted and s not in granted]
    if missing:
        log.warning("consent did not grant all scopes for %s; missing: %s", channel_key, ", ".join(missing))

    info: dict[str, Any] | None = None
    if expected_channel_id:
        info = whoami(creds, youtube=youtube_factory(creds) if youtube_factory else None)
        if info["channel_id"] != expected_channel_id:
            raise WrongChannelError(
                f"Authorised channel {info['channel_id']} ({info['title']!r}) is not the configured channel "
                f"{expected_channel_id} for {channel_key!r}. Run the auth command again and pick the right Brand "
                "Account on the consent screen. Nothing was stored."
            )

    save_credentials(channel_key, creds, store=store)
    if session is not None:
        from ytagent import audit

        audit.record(
            session, actor or audit.SYSTEM, "youtube.authorized", "channel", channel_key,
            channel_id=(info or {}).get("channel_id"), missing_scopes=missing,
        )
    log.info("stored YouTube OAuth token for %s", channel_key)
    return creds


def get_credentials(
    channel_key: str,
    *,
    store: Any | None = None,
    request: Any | None = None,
) -> Credentials:
    """Load the stored token for ``channel_key``, refreshing (and re-persisting) it if expired.

    Raises:
        NotAuthorizedError: no token stored, the token cannot be refreshed, or Google revoked it
            (``invalid_grant``). The message tells the user to run ``ytagent youtube auth <key>``.
    """
    st = _store(store)
    info = st.get_json(secret_name(channel_key))
    if not info:
        raise _not_authorized(channel_key, "no stored token")
    try:
        creds = Credentials.from_authorized_user_info(info)
    except (ValueError, KeyError) as exc:
        raise _not_authorized(channel_key, f"stored token is malformed ({exc})") from exc

    if creds.valid:
        return creds
    if not creds.refresh_token:
        raise _not_authorized(channel_key, "token expired and has no refresh token")
    try:
        creds.refresh(request or Request())
    except RefreshError as exc:
        raise _not_authorized(channel_key, f"token refresh was rejected ({exc})") from exc
    save_credentials(channel_key, creds, store=st)
    log.debug("refreshed YouTube token for %s", channel_key)
    return creds


def whoami(creds: Credentials | None = None, *, youtube: Any | None = None) -> dict[str, str | None]:
    """Identify the channel a token belongs to: ``{"channel_id", "title", "custom_url"}``.

    Costs 1 Data API unit (channels.list). Pass ``youtube`` to reuse/fake the API resource.
    """
    yt = youtube if youtube is not None else build_youtube(creds)
    resp = execute(yt.channels().list(part="snippet", mine=True), what="channels.list(mine)")
    items = resp.get("items") or []
    if not items:
        raise NotAuthorizedError(
            "This Google account has no YouTube channel. Re-run the auth command and choose the Brand Account "
            "that owns the channel on the consent screen."
        )
    ch = items[0]
    snippet = ch.get("snippet", {})
    return {"channel_id": ch.get("id"), "title": snippet.get("title"), "custom_url": snippet.get("customUrl")}
