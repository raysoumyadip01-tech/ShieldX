"""
Temporary, explicitly authorized one-time user bootstrap utility for ShieldX.

Creates the four core RBAC role accounts (admin, analyst, reviewer, auditor)
if they do not already exist, without resetting tables or overwriting users.

Usage:
  Local (from repo root):
    ENABLE_ONE_TIME_BOOTSTRAP=true python -m backend.app.bootstrap_users --confirm-bootstrap
  Render Shell (inside /app):
    ENABLE_ONE_TIME_BOOTSTRAP=true python -m app.bootstrap_users --confirm-bootstrap
"""

from __future__ import annotations

import argparse
import os
import secrets
import sys
import tempfile
from pathlib import Path

from sqlalchemy import or_

from .audit_service import create_audit_event
from .core.security import hash_password
from .database import SessionLocal, init_db
from .models import User
from .rbac import Role

BOOTSTRAP_ACCOUNTS = (
    {
        "username": "admin",
        "email": "admin@shieldx.local",
        "name": "ShieldX Administrator",
        "role": Role.ADMINISTRATOR.value,
        "env_var": "BOOTSTRAP_ADMIN_PASSWORD",
    },
    {
        "username": "analyst",
        "email": "analyst@shieldx.local",
        "name": "ShieldX Analyst",
        "role": Role.ANALYST.value,
        "env_var": "BOOTSTRAP_ANALYST_PASSWORD",
    },
    {
        "username": "reviewer",
        "email": "reviewer@shieldx.local",
        "name": "ShieldX Reviewer",
        "role": Role.REVIEWER.value,
        "env_var": "BOOTSTRAP_REVIEWER_PASSWORD",
    },
    {
        "username": "auditor",
        "email": "auditor@shieldx.local",
        "name": "ShieldX Auditor",
        "role": Role.AUDITOR.value,
        "env_var": "BOOTSTRAP_AUDITOR_PASSWORD",
    },
)


def _is_bootstrap_env_enabled() -> bool:
    return os.getenv("ENABLE_ONE_TIME_BOOTSTRAP", "").strip().lower() == "true"


def _resolve_password(env_var: str) -> tuple[str, str]:
    """
    Return (plaintext_password, source) without ever using hardcoded defaults.
    Reads operator-supplied env var if provided (>= 12 chars), otherwise generates
    a unique cryptographically random password.
    """
    supplied = (os.getenv(env_var) or "").strip()
    if supplied:
        if len(supplied) < 12:
            raise ValueError(
                f"{env_var} must be at least 12 characters long when provided."
            )
        return supplied, "env"
    return secrets.token_urlsafe(18), "generated"


def _write_credentials_file(path: Path, entries: list[tuple[str, str, str]]) -> None:
    """Write generated credentials to a 0600 file; never log or print them."""
    lines = [
        "# ShieldX One-Time Bootstrap Credentials",
        "# Copy these to a secure password manager, then delete this file immediately.",
        "",
    ]
    for username, role, password in entries:
        lines.append(f"{role} | username={username} | password={password}")
    content = "\n".join(lines) + "\n"

    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(path), flags, 0o600)
    try:
        os.write(fd, content.encode("utf-8"))
    finally:
        os.close(fd)
    try:
        os.chmod(str(path), 0o600)
    except OSError:
        pass


def bootstrap_role_users(
    *,
    confirm_bootstrap: bool,
    output_file: Path | None = None,
    session_factory=SessionLocal,
    run_init_db: bool = True,
) -> dict:
    """
    Safely bootstrap the four ShieldX role accounts if missing.
    Requires both ENABLE_ONE_TIME_BOOTSTRAP=true and confirm_bootstrap=True.
    """
    if not _is_bootstrap_env_enabled():
        raise PermissionError(
            "Bootstrap refused: ENABLE_ONE_TIME_BOOTSTRAP=true is required."
        )
    if not confirm_bootstrap:
        raise PermissionError(
            "Bootstrap refused: --confirm-bootstrap flag is required."
        )

    if run_init_db:
        init_db()

    db = session_factory()
    created: list[dict[str, str]] = []
    skipped: list[dict[str, str]] = []
    generated_credentials: list[tuple[str, str, str]] = []

    creds_path: Path | None = None
    wrote_creds_file = False

    try:
        for spec in BOOTSTRAP_ACCOUNTS:
            existing = (
                db.query(User)
                .filter(
                    or_(
                        User.username == spec["username"],
                        User.email == spec["email"],
                    )
                )
                .first()
            )
            if existing is not None:
                skipped.append(
                    {"username": spec["username"], "role": spec["role"]}
                )
                continue

            plaintext_pw, source = _resolve_password(spec["env_var"])
            user = User(
                username=spec["username"],
                email=spec["email"],
                name=spec["name"],
                role=spec["role"],
                password_hash=hash_password(plaintext_pw),
                is_active=True,
                token_version=1,
            )
            db.add(user)
            db.flush()

            create_audit_event(
                db,
                action="USER_CREATED",
                result="SUCCESS",
                actor_id=None,
                actor_role=Role.SYSTEM.value,
                details=(
                    f"bootstrap=one_time;target_user_id={user.id};"
                    f"username={user.username};role={user.role}"
                ),
            )

            created.append({"username": user.username, "role": user.role})
            if source == "generated":
                generated_credentials.append(
                    (user.username, user.role, plaintext_pw)
                )

        if generated_credentials:
            creds_path = output_file or (
                Path(tempfile.gettempdir()) / "shieldx_bootstrap_credentials.txt"
            )
            _write_credentials_file(creds_path, generated_credentials)
            wrote_creds_file = True

        db.commit()
    except Exception:
        db.rollback()
        if wrote_creds_file and creds_path and creds_path.exists():
            try:
                creds_path.unlink()
            except OSError:
                pass
        raise
    finally:
        db.close()

    return {
        "created": created,
        "skipped": skipped,
        "credentials_file": str(creds_path) if creds_path else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="One-time, non-destructive ShieldX role account bootstrap."
    )
    parser.add_argument(
        "--confirm-bootstrap",
        action="store_true",
        help="Explicitly confirm one-time bootstrap execution.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=None,
        help="Optional 0600 file path for auto-generated credentials.",
    )
    args = parser.parse_args(argv)

    try:
        summary = bootstrap_role_users(
            confirm_bootstrap=args.confirm_bootstrap,
            output_file=args.output_file,
        )
    except (PermissionError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(
        f"Bootstrap complete: created={len(summary['created'])}, "
        f"skipped={len(summary['skipped'])}"
    )
    for item in summary["created"]:
        print(f"  CREATED: username={item['username']} role={item['role']}")
    for item in summary["skipped"]:
        print(f"  SKIPPED (already exists): username={item['username']} role={item['role']}")
    if summary["credentials_file"]:
        print(
            "Generated credentials written to (0600): "
            f"{summary['credentials_file']}"
        )
        print(
            "View them in this shell, save them securely, and delete the file immediately."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
