from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import (
    cleanup_expired_revoked_tokens,
    create_access_token,
    hash_password,
)
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import RevokedToken, User


@pytest.fixture()
def lifecycle_env(tmp_path):
    db_path = tmp_path / "test_phase6b6.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    TestingSessionLocal = sessionmaker(
        bind=engine, autocommit=False, autoflush=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=engine)

    def override_get_db():
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db

    db = TestingSessionLocal()
    admin = User(
        username="admin_6b6",
        email="admin_6b6@shieldx.io",
        name="Admin 6B6",
        role="Administrator",
        password_hash=hash_password("AdminPass123"),
        is_active=True,
    )
    analyst = User(
        username="analyst_6b6",
        email="analyst_6b6@shieldx.io",
        name="Analyst 6B6",
        role="Analyst",
        password_hash=hash_password("AnalystPass123"),
        is_active=True,
    )
    reviewer = User(
        username="reviewer_6b6",
        email="reviewer_6b6@shieldx.io",
        name="Reviewer 6B6",
        role="Reviewer",
        password_hash=hash_password("ReviewerPass123"),
        is_active=True,
    )
    auditor = User(
        username="auditor_6b6",
        email="auditor_6b6@shieldx.io",
        name="Auditor 6B6",
        role="Auditor",
        password_hash=hash_password("AuditorPass123"),
        is_active=True,
    )
    db.add_all([admin, analyst, reviewer, auditor])
    db.commit()
    for u in (admin, analyst, reviewer, auditor):
        db.refresh(u)
    db.close()

    client = TestClient(app)
    yield {
        "client": client,
        "SessionLocal": TestingSessionLocal,
        "users": {
            "admin": admin,
            "analyst": analyst,
            "reviewer": reviewer,
            "auditor": auditor,
        },
    }

    app.dependency_overrides.clear()
    engine.dispose()


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(
        user_id=user.id,
        username=user.username,
        role=user.role,
        token_version=user.token_version or 1,
    )
    return {"Authorization": f"Bearer {token}"}


def test_expired_vs_unexpired_cleanup_and_repeated_runs(lifecycle_env):
    SessionLocal = lifecycle_env["SessionLocal"]
    admin = lifecycle_env["users"]["admin"]
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    db = SessionLocal()
    db.add_all(
        [
            RevokedToken(
                jti="expired-1",
                user_id=admin.id,
                expires_at=now_utc - timedelta(minutes=10),
            ),
            RevokedToken(
                jti="expired-2",
                user_id=admin.id,
                expires_at=now_utc - timedelta(hours=2),
            ),
            RevokedToken(
                jti="active-1",
                user_id=admin.id,
                expires_at=now_utc + timedelta(minutes=30),
            ),
            RevokedToken(
                jti="no-exp-1",
                user_id=admin.id,
                expires_at=None,
            ),
        ]
    )
    db.commit()

    deleted_first = cleanup_expired_revoked_tokens(db, now=now_utc)
    db.commit()
    assert deleted_first == 2

    remaining_jtis = {r.jti for r in db.query(RevokedToken).all()}
    assert remaining_jtis == {"active-1", "no-exp-1"}

    # Repeated cleanup deletes 0
    deleted_second = cleanup_expired_revoked_tokens(db, now=now_utc)
    db.commit()
    assert deleted_second == 0
    db.close()


def test_timezone_offset_and_naive_timestamps_handled_correctly(lifecycle_env):
    SessionLocal = lifecycle_env["SessionLocal"]
    admin = lifecycle_env["users"]["admin"]
    base_utc = datetime(2026, 12, 24, 12, 0, 0, tzinfo=timezone.utc)
    ist = timezone(timedelta(hours=5, minutes=30))
    # 17:30+05:30 == 12:00 UTC
    now_ist = datetime(2026, 12, 24, 17, 30, 0, tzinfo=ist)

    db = SessionLocal()
    # 11:55 UTC (naive) -> expired relative to 12:00 UTC (would NOT be < 17:30 if offset weren't converted!)
    db.add(
        RevokedToken(
            jti="tz-expired",
            user_id=admin.id,
            expires_at=datetime(2026, 12, 24, 11, 55, 0),
        )
    )
    # 12:05 UTC (naive) -> unexpired relative to 12:00 UTC (would be falsely deleted if 17:30 IST weren't converted!)
    db.add(
        RevokedToken(
            jti="tz-active",
            user_id=admin.id,
            expires_at=datetime(2026, 12, 24, 12, 5, 0),
        )
    )
    db.commit()

    deleted = cleanup_expired_revoked_tokens(db, now=now_ist)
    db.commit()
    assert deleted == 1
    remaining = [r.jti for r in db.query(RevokedToken).all()]
    assert remaining == ["tz-active"]
    db.close()


def test_concurrent_cleanup_safe(lifecycle_env):
    SessionLocal = lifecycle_env["SessionLocal"]
    admin = lifecycle_env["users"]["admin"]
    now_utc = datetime.now(timezone.utc).replace(tzinfo=None)

    db = SessionLocal()
    for i in range(15):
        db.add(
            RevokedToken(
                jti=f"conc-exp-{i}",
                user_id=admin.id,
                expires_at=now_utc - timedelta(minutes=5),
            )
        )
    db.add(
        RevokedToken(
            jti="conc-active",
            user_id=admin.id,
            expires_at=now_utc + timedelta(minutes=45),
        )
    )
    db.commit()
    db.close()

    def _run_cleanup(_idx: int) -> int:
        s = SessionLocal()
        try:
            cnt = cleanup_expired_revoked_tokens(s)
            s.commit()
            return cnt
        finally:
            s.close()

    with ThreadPoolExecutor(max_workers=4) as pool:
        counts = list(pool.map(_run_cleanup, range(4)))

    assert sum(counts) == 15
    db = SessionLocal()
    assert [r.jti for r in db.query(RevokedToken).all()] == ["conc-active"]
    db.close()


def test_unauthorized_cleanup_rejected_and_auth_preserved_after_cleanup(lifecycle_env):
    client = lifecycle_env["client"]
    SessionLocal = lifecycle_env["SessionLocal"]
    admin = lifecycle_env["users"]["admin"]
    analyst = lifecycle_env["users"]["analyst"]
    reviewer = lifecycle_env["users"]["reviewer"]
    auditor = lifecycle_env["users"]["auditor"]

    # Unauthenticated & non-admin roles rejected
    assert client.post("/api/v1/admin/tokens/cleanup").status_code in (401, 403)
    for denied in (analyst, reviewer, auditor):
        assert (
            client.post("/api/v1/admin/tokens/cleanup", headers=_auth(denied)).status_code
            == 403
        )

    # Analyst logs in and logs out -> unexpired revoked token
    analyst_token = client.post(
        "/api/v1/auth/login",
        json={"username": "analyst_6b6", "password": "AnalystPass123"},
    ).json()["access_token"]
    assert (
        client.post(
            "/api/v1/auth/logout",
            headers={"Authorization": f"Bearer {analyst_token}"},
        ).status_code
        == 200
    )

    # Add an already-expired revoked token
    db = SessionLocal()
    db.add(
        RevokedToken(
            jti="old-expired-jti",
            user_id=admin.id,
            expires_at=datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=1),
        )
    )
    db.commit()
    db.close()

    # Admin triggers cleanup -> only expired record removed
    cleanup_resp = client.post("/api/v1/admin/tokens/cleanup", headers=_auth(admin))
    assert cleanup_resp.status_code == 200
    assert cleanup_resp.json() == {"status": "cleaned", "deleted_expired": 1}

    # Unexpired revoked analyst token is STILL rejected after cleanup
    assert (
        client.get(
            "/api/v1/screenings",
            headers={"Authorization": f"Bearer {analyst_token}"},
        ).status_code
        == 401
    )
    # Admin active token still works
    assert client.get("/api/v1/screenings", headers=_auth(admin)).status_code == 200
