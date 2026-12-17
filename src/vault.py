"""Fernet-encrypted local credential vault for domain logins (zero LLM leakage)."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from cryptography.fernet import Fernet, InvalidToken

from src.config import DEFAULT_VAULT_FILE_PATH, DEFAULT_VAULT_KEY_PATH


class VaultError(RuntimeError):
    """Raised when vault key/ciphertext operations fail (never includes secrets)."""


@dataclass(frozen=True)
class DomainCredential:
    """Decrypted credential entry for a single normalized domain."""

    domain: str
    username: str
    password: str
    notes: str = ""

    def __repr__(self) -> str:
        return (
            f"DomainCredential(domain={self.domain!r}, username={self.username!r}, "
            f"password='***', notes={self.notes!r})"
        )


def normalize_domain(url_or_domain: str) -> str:
    """Normalize a URL or hostname to lowercase root host without scheme, ``www.``, or port."""
    raw = (url_or_domain or "").strip()
    if not raw:
        return ""
    candidate = raw if "://" in raw else f"https://{raw}"
    parsed = urlparse(candidate)
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if host.startswith("www."):
        host = host[4:]
    return host


class CredentialVault:
    """Local Fernet-encrypted JSON store mapping normalized domains to login credentials."""

    def __init__(
        self,
        *,
        key_path: Path = DEFAULT_VAULT_KEY_PATH,
        vault_path: Path = DEFAULT_VAULT_FILE_PATH,
    ) -> None:
        self._key_path = Path(key_path).expanduser()
        self._vault_path = Path(vault_path).expanduser()

    @property
    def key_path(self) -> Path:
        return self._key_path

    @property
    def vault_path(self) -> Path:
        return self._vault_path

    def ensure_key_file(self) -> Path:
        """Create parent directory and 0o600 Fernet key file if missing, returning its path."""
        self._key_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self._key_path.parent, 0o700)
        except OSError:
            pass
        if not self._key_path.is_file():
            key_bytes = Fernet.generate_key()
            self._key_path.write_bytes(key_bytes)
        os.chmod(self._key_path, 0o600)
        return self._key_path

    def _load_fernet(self) -> Fernet:
        if not self._key_path.is_file():
            raise VaultError(f"Vault key file not found: {self._key_path}")
        try:
            key_bytes = self._key_path.read_bytes().strip()
            return Fernet(key_bytes)
        except Exception as exc:
            raise VaultError(f"Invalid vault key at {self._key_path}: {exc}") from exc

    def _load_store(self) -> dict[str, dict[str, str]]:
        if not self._vault_path.is_file():
            return {}
        fernet = self._load_fernet()
        try:
            token = self._vault_path.read_bytes().strip()
            plaintext = fernet.decrypt(token)
            payload = json.loads(plaintext.decode("utf-8"))
        except (InvalidToken, ValueError, OSError) as exc:
            raise VaultError("Failed to decrypt credential vault (invalid key or tampered data).") from exc
        if not isinstance(payload, dict):
            raise VaultError("Corrupted credential vault format.")
        return payload

    def _save_store(self, store: dict[str, dict[str, str]]) -> None:
        self.ensure_key_file()
        fernet = self._load_fernet()
        self._vault_path.parent.mkdir(parents=True, exist_ok=True)
        raw_json = json.dumps(store, ensure_ascii=False, sort_keys=True).encode("utf-8")
        encrypted = fernet.encrypt(raw_json)
        self._vault_path.write_bytes(encrypted)
        try:
            os.chmod(self._vault_path, 0o600)
        except OSError:
            pass

    def set_credential(
        self,
        domain: str,
        username: str,
        password: str,
        notes: str = "",
    ) -> DomainCredential:
        """Encrypt and persist a credential entry for ``domain``."""
        norm_domain = normalize_domain(domain)
        if not norm_domain:
            raise VaultError("Domain cannot be empty.")
        if not username.strip():
            raise VaultError("Username cannot be empty.")
        if not password:
            raise VaultError("Password cannot be empty.")

        self.ensure_key_file()
        store = self._load_store()
        store[norm_domain] = {
            "username": username,
            "password": password,
            "notes": notes,
        }
        self._save_store(store)
        return DomainCredential(
            domain=norm_domain,
            username=username,
            password=password,
            notes=notes,
        )

    def get_credential(self, url_or_domain: str) -> DomainCredential | None:
        """Return decrypted credential for ``url_or_domain``, or ``None`` if absent."""
        norm_domain = normalize_domain(url_or_domain)
        if not norm_domain or not self._vault_path.is_file():
            return None
        store = self._load_store()
        entry = store.get(norm_domain)
        if not isinstance(entry, dict):
            return None
        return DomainCredential(
            domain=norm_domain,
            username=str(entry.get("username", "")),
            password=str(entry.get("password", "")),
            notes=str(entry.get("notes", "")),
        )

    def has_credential(self, url_or_domain: str) -> bool:
        """Return True when the vault has a stored entry for ``url_or_domain``."""
        norm_domain = normalize_domain(url_or_domain)
        if not norm_domain or not self._vault_path.is_file() or not self._key_path.is_file():
            return False
        try:
            return self.get_credential(norm_domain) is not None
        except VaultError:
            return False

    def list_domains(self) -> list[str]:
        """Return sorted normalized domain names stored in the vault."""
        if not self._vault_path.is_file():
            return []
        return sorted(self._load_store().keys())
