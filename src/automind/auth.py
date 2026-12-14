"""API keys: issue, check, revoke. Only a SHA-256 of each key is stored.

    python -m automind.auth create --user alice --role customer   # prints the key once
    python -m automind.auth list
    python -m automind.auth revoke <key-prefix>

Clients send the key as `Authorization: Bearer <key>` or `X-API-Key: <key>`.
"""
import argparse
import hashlib
import secrets
import sys

from automind.access import Principal
from automind.config import get_settings
from automind.db import connection

PREFIX = "am_"


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def create_key(user_id: str, role: str) -> str:
    if role not in get_settings().role_doc_types:
        raise ValueError(f"unknown role {role!r}; known: {sorted(get_settings().role_doc_types)}")
    key = PREFIX + secrets.token_urlsafe(32)
    with connection() as conn:
        conn.execute("INSERT INTO api_keys (key_hash, user_id, role) VALUES (%s, %s, %s)",
                     (hash_key(key), user_id, role))
        conn.commit()
    return key


def authenticate(key: str) -> Principal | None:
    """The key's owner, or None for an unknown or revoked key."""
    if not key or not key.startswith(PREFIX):
        return None
    with connection() as conn:
        row = conn.execute("SELECT user_id, role FROM api_keys WHERE key_hash = %s "
                           "AND revoked_at IS NULL", (hash_key(key),)).fetchone()
    return Principal(*row) if row else None


def revoke(hash_prefix: str) -> int:
    with connection() as conn:
        n = conn.execute("UPDATE api_keys SET revoked_at = now() WHERE key_hash LIKE %s "
                         "AND revoked_at IS NULL", (hash_prefix + "%",)).rowcount
        conn.commit()
    return n


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m automind.auth")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("create")
    c.add_argument("--user", required=True)
    c.add_argument("--role", required=True)
    sub.add_parser("list")
    r = sub.add_parser("revoke")
    r.add_argument("hash_prefix", help="first characters of the key hash, from `list`")
    args = ap.parse_args()

    if args.cmd == "create":
        print(create_key(args.user, args.role))
        print("Store this key now: it is not shown again.", file=sys.stderr)
    elif args.cmd == "list":
        with connection() as conn:
            for h, user, role, created, revoked in conn.execute(
                    "SELECT key_hash, user_id, role, created_at, revoked_at FROM api_keys "
                    "ORDER BY created_at"):
                print(f"{h[:12]}  {user:<20} {role:<10} {created:%Y-%m-%d}"
                      f"{'  revoked' if revoked else ''}")
    else:
        print(f"revoked {revoke(args.hash_prefix)} key(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
