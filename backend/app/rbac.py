from enum import Enum

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .core.security import decode_access_token
from .database import get_db
from .models import RevokedToken, User

security = HTTPBearer()


class Role(str, Enum):
    ADMINISTRATOR = "Administrator"
    ANALYST = "Analyst"
    REVIEWER = "Reviewer"
    AUDITOR = "Auditor"
    SYSTEM = "SYSTEM"


ROLE_PERMISSIONS = {
    Role.ADMINISTRATOR: {
        "screen": True,
        "review": True,
        "audit": True,
        "admin": True,
    },

    Role.ANALYST: {
        "screen": True,
        "review": False,
        "audit": False,
        "admin": False,
    },

    Role.REVIEWER: {
        "screen": False,
        "review": True,
        "audit": False,
        "admin": False,
    },

    Role.AUDITOR: {
        "screen": False,
        "review": False,
        "audit": True,
        "admin": False,
    },

    Role.SYSTEM: {
        "screen": True,
        "review": False,
        "audit": True,
        "admin": False,
    },
}


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
) -> User:
    """
    Decode the JWT and load the active, trusted User record from the database.
    """
    try:
        payload = decode_access_token(credentials.credentials)
        user_id_raw = payload.get("sub")
        jti = payload.get("jti")
        token_version = payload.get("tv")
        if user_id_raw is None or not jti:
            raise HTTPException(
                status_code=401,
                detail="Authentication token is missing required claims.",
            )
        user_id = int(user_id_raw)
    except HTTPException:
        raise
    except (TypeError, ValueError):
        raise HTTPException(
            status_code=401,
            detail="Authentication token has an invalid user ID.",
        )
    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid or expired authentication token.",
        )

    is_revoked = (
        db.query(RevokedToken.id)
        .filter(RevokedToken.jti == jti)
        .first()
    )
    if is_revoked is not None:
        raise HTTPException(
            status_code=401,
            detail="Authentication token has been revoked.",
        )

    user = (
        db.query(User)
        .filter(User.id == user_id, User.is_active.is_(True))
        .first()
    )
    if not user:
        raise HTTPException(
            status_code=401,
            detail="Authenticated user account is missing or inactive.",
        )

    if token_version is None or int(token_version) != int(user.token_version or 1):
        raise HTTPException(
            status_code=401,
            detail="Authentication token is no longer valid.",
        )

    try:
        Role(user.role)
    except ValueError:
        raise HTTPException(
            status_code=403,
            detail="Authenticated user has an invalid role.",
        )

    return user


def get_current_role(
    user: User = Depends(get_current_user),
) -> Role:
    """
    Resolve the ShieldX role from the trusted database User record.
    """
    return Role(user.role)


def get_current_user_id(
    user: User = Depends(get_current_user),
) -> int:
    """
    Resolve the authenticated ShieldX user's database ID from the trusted User record.
    """
    return user.id


def require_permission(permission: str):
    """
    Create a FastAPI dependency that requires a specific permission.
    """

    def dependency(
        role: Role = Depends(get_current_role),
    ):
        permissions = ROLE_PERMISSIONS.get(role, {})

        if not permissions.get(permission, False):
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Role '{role.value}' is not authorized "
                    f"for '{permission}' operations."
                ),
            )

        return role

    return dependency


def require_user_with_permission(permission: str):
    """
    Create a FastAPI dependency that requires a specific permission
    and returns the authenticated database User.
    """

    def dependency(
        user: User = Depends(get_current_user),
    ) -> User:
        role = Role(user.role)
        permissions = ROLE_PERMISSIONS.get(role, {})

        if not permissions.get(permission, False):
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Role '{role.value}' is not authorized "
                    f"for '{permission}' operations."
                ),
            )

        return user

    return dependency


def require_user_with_any_permission(*allowed_permissions: str):
    """
    Create a FastAPI dependency that requires at least one of the listed
    permissions and returns the authenticated database User.
    """

    def dependency(
        user: User = Depends(get_current_user),
    ) -> User:
        role = Role(user.role)
        permissions = ROLE_PERMISSIONS.get(role, {})

        if not any(permissions.get(perm, False) for perm in allowed_permissions):
            raise HTTPException(
                status_code=403,
                detail=(
                    f"Role '{role.value}' is not authorized "
                    "for this operation."
                ),
            )

        return user

    return dependency