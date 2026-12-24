import os
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import jwt
from dotenv import load_dotenv
from pwdlib import PasswordHash

load_dotenv()
# ---------------------------------------------------------------------------
# Password hashing
# ---------------------------------------------------------------------------

password_hash = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """Create a secure password hash."""
    return password_hash.hash(password)


def verify_password(password: str, hashed_password: str) -> bool:
    """Verify a password against its stored hash."""
    return password_hash.verify(password, hashed_password)


# ---------------------------------------------------------------------------
# JWT authentication
# ---------------------------------------------------------------------------

JWT_SECRET_KEY = os.getenv("JWT_SECRET_KEY")

if not JWT_SECRET_KEY:
    raise RuntimeError(
        "JWT_SECRET_KEY is not configured."
    )

JWT_ALGORITHM = "HS256"
JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "60"))


def create_access_token(
    user_id: int,
    username: str,
    role: str,
    token_version: int = 1,
) -> str:
    """Create a JWT access token for an authenticated ShieldX user."""

    expires_at = datetime.now(timezone.utc) + timedelta(
        minutes=JWT_EXPIRE_MINUTES
    )

    payload = {
        "sub": str(user_id),
        "username": username,
        "role": role,
        "jti": uuid4().hex,
        "tv": token_version,
        "exp": expires_at,
    }

    return jwt.encode(
        payload,
        JWT_SECRET_KEY,
        algorithm=JWT_ALGORITHM,
    )


def decode_access_token(token: str) -> dict:
    """Decode and validate a ShieldX JWT access token."""

    return jwt.decode(
        token,
        JWT_SECRET_KEY,
        algorithms=[JWT_ALGORITHM],
    )


def cleanup_expired_revoked_tokens(db, *, now: datetime | None = None) -> int:
    """Delete only expired RevokedToken rows; preserve active revocations and token_version."""
    from ..models import RevokedToken

    cutoff = now or datetime.now(timezone.utc)
    if cutoff.tzinfo is not None:
        cutoff = cutoff.astimezone(timezone.utc).replace(tzinfo=None)
    deleted = (
        db.query(RevokedToken)
        .filter(
            RevokedToken.expires_at.isnot(None),
            RevokedToken.expires_at < cutoff,
        )
        .delete(synchronize_session=False)
    )
    return int(deleted or 0)