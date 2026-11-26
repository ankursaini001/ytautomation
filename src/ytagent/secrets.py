"""Secret storage for OAuth tokens and API keys.

Default backend is the OS keychain via ``keyring`` (Windows Credential Manager, macOS Keychain, Secret Service),
so tokens never sit in the repo or in plain files. The ``file`` backend exists for headless servers without a
keychain; on a VPS prefer a real secrets manager and inject values as environment variables.

Environment variables override stored values: ``YTAGENT_SECRET_<NAME>`` (name upper-cased, non-alnum -> _).
"""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


def _env_name(name: str) -> str:
    return "YTAGENT_SECRET_" + re.sub(r"[^A-Za-z0-9]", "_", name).upper()


class SecretStore:
    def __init__(self, backend: str | None = None, service: str | None = None, file_dir: Path | None = None):
        from ytagent.config import get_settings

        s = get_settings()
        self.backend = backend or s.secrets_backend
        self.service = service or s.keyring_service
        self.file_dir = file_dir or (s.data_dir / "secrets")

    # -- strings
    def get(self, name: str) -> str | None:
        env = os.environ.get(_env_name(name))
        if env:
            return env
        if self.backend == "keyring":
            import keyring

            return keyring.get_password(self.service, name)
        p = self.file_dir / f"{name}.secret"
        return p.read_text(encoding="utf-8") if p.exists() else None

    def set(self, name: str, value: str) -> None:
        if self.backend == "keyring":
            import keyring

            keyring.set_password(self.service, name, value)
            return
        log.warning("storing secret %r in a plain file; use the keyring backend or a secrets manager in production", name)
        self.file_dir.mkdir(parents=True, exist_ok=True)
        p = self.file_dir / f"{name}.secret"
        p.write_text(value, encoding="utf-8")
        try:
            os.chmod(p, 0o600)
        except OSError:
            pass

    def delete(self, name: str) -> None:
        if self.backend == "keyring":
            import keyring
            from keyring.errors import PasswordDeleteError

            try:
                keyring.delete_password(self.service, name)
            except PasswordDeleteError:
                pass
            return
        (self.file_dir / f"{name}.secret").unlink(missing_ok=True)

    # -- JSON blobs (OAuth tokens)
    def get_json(self, name: str) -> dict[str, Any] | None:
        raw = self.get(name)
        return json.loads(raw) if raw else None

    def set_json(self, name: str, value: dict[str, Any]) -> None:
        self.set(name, json.dumps(value, separators=(",", ":"), sort_keys=True))
