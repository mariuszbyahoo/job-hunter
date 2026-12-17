"""Interactive CLI helper for managing the local Fernet-encrypted CredentialVault."""

from __future__ import annotations

import argparse
import getpass
from collections.abc import Callable, Sequence

from src.config import DEFAULT_VAULT_FILE_PATH, DEFAULT_VAULT_KEY_PATH
from src.vault import CredentialVault


def run_vault_cli(
    argv: Sequence[str] | None = None,
    *,
    input_fn: Callable[[str], str] = input,
    getpass_fn: Callable[[str], str] = getpass.getpass,
) -> int:
    """Initialize vault key, add domain credentials via getpass, or list domains."""
    parser = argparse.ArgumentParser(description="Manage local encrypted Job Hunter credentials.")
    parser.add_argument("--init", action="store_true", help="Initialize 0o600 Fernet key file.")
    parser.add_argument("--add", metavar="DOMAIN", help="Add or update credentials for a domain.")
    parser.add_argument("--list", action="store_true", help="List stored credential domains.")
    parser.add_argument("--key-path", default=str(DEFAULT_VAULT_KEY_PATH))
    parser.add_argument("--vault-path", default=str(DEFAULT_VAULT_FILE_PATH))
    args = parser.parse_args(list(argv) if argv is not None else None)

    vault = CredentialVault(key_path=args.key_path, vault_path=args.vault_path)
    if args.init:
        key_path = vault.ensure_key_file()
        print(f"Vault key ready: {key_path}")
        return 0
    if args.add:
        username = input_fn(f"Username/email for {args.add}: ").strip()
        password = getpass_fn(f"Password for {args.add} (hidden): ")
        notes = input_fn("Optional notes: ").strip()
        stored = vault.set_credential(args.add, username, password, notes=notes)
        print(f"Saved encrypted credential for {stored.domain} ({vault.vault_path})")
        return 0
    if args.list:
        domains = vault.list_domains()
        print("Stored vault domains:", ", ".join(domains) if domains else "(none)")
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(run_vault_cli())
