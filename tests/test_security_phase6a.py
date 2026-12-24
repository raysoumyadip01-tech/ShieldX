import importlib

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import hash_password
from backend.app.database import Base, get_db
from backend.app.main import app, get_allowed_origins
from backend.app.models import RevokedToken, User


@pytest.fixture()
def sec_env(tmp_path):
    db_path = tmp_path / "test_phase6a.db"
    db_url = f"sqlite:///{db_path.as_posix()}"
    engine = create_engine(db_url, connect_args={"check_same_thread": False})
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
        username="admin6a",
        email="admin6a@shieldx.io",
        name="Admin 6A",
        role="Administrator",
        password_hash=hash_password("AdminPass123"),
        is_active=True,
    )
    analyst = User(
        username="analyst6a",
        email="analyst6a@shieldx.io",
        name="Analyst 6A",
        role="Analyst",
        password_hash=hash_password("AnalystPass123"),
        is_active=True,
    )
    db.add_all([admin, analyst])
    db.commit()
    db.refresh(admin)
    db.refresh(analyst)
    db.close()

    client = TestClient(app)
    yield {
        "client": client,
        "db_url": db_url,
        "engine": engine,
        "SessionLocal": TestingSessionLocal,
        "admin": admin,
        "analyst": analyst,
    }

    app.dependency_overrides.clear()
    engine.dispose()


def test_revoked_jwt_rejected_across_endpoints_and_restarts(sec_env):
    client = sec_env["client"]
    SessionLocal = sec_env["SessionLocal"]

    login_resp = client.post(
        "/api/v1/auth/login",
        json={"username": "admin6a", "password": "AdminPass123"},
    )
    assert login_resp.status_code == 200
    token = login_resp.json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Token works before logout
    assert client.get("/api/v1/screenings", headers=headers).status_code == 200
    assert client.get("/api/v1/audit/logs", headers=headers).status_code == 200

    # Logout revokes token
    logout_resp = client.post("/api/v1/auth/logout", headers=headers)
    assert logout_resp.status_code == 200

    # Verify raw JWT is NOT stored in revoked_tokens
    db = SessionLocal()
    revoked_rows = db.query(RevokedToken).all()
    assert len(revoked_rows) == 1
    assert revoked_rows[0].jti != token
    assert token not in (revoked_rows[0].jti or "")
    db.close()

    # Revoked token immediately rejected on protected endpoints
    assert client.get("/api/v1/screenings", headers=headers).status_code == 401
    assert client.get("/api/v1/audit/logs", headers=headers).status_code == 401
    assert client.post("/api/v1/auth/logout", headers=headers).status_code == 401

    # Survives application restart
    sec_env["engine"].dispose()
    restarted_engine = create_engine(
        sec_env["db_url"], connect_args={"check_same_thread": False}
    )
    RestartedSession = sessionmaker(
        bind=restarted_engine, autocommit=False, autoflush=False, expire_on_commit=False
    )

    def override_restarted():
        db = RestartedSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_restarted
    restarted_client = TestClient(app)
    assert restarted_client.get("/api/v1/screenings", headers=headers).status_code == 401
    restarted_engine.dispose()


def test_role_change_and_deactivation_invalidate_existing_tokens(sec_env):
    client = sec_env["client"]
    admin = sec_env["admin"]
    analyst = sec_env["analyst"]

    admin_token = client.post(
        "/api/v1/auth/login",
        json={"username": "admin6a", "password": "AdminPass123"},
    ).json()["access_token"]
    analyst_token = client.post(
        "/api/v1/auth/login",
        json={"username": "analyst6a", "password": "AnalystPass123"},
    ).json()["access_token"]

    # Analyst token works initially
    assert (
        client.get(
            "/api/v1/screenings", headers={"Authorization": f"Bearer {analyst_token}"}
        ).status_code
        == 200
    )

    # Admin changes Analyst's role -> old token_version invalidated
    upd = client.patch(
        f"/api/v1/admin/users/{analyst.id}/role",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"role": "Reviewer"},
    )
    assert upd.status_code == 200
    assert (
        client.get(
            "/api/v1/screenings", headers={"Authorization": f"Bearer {analyst_token}"}
        ).status_code
        == 401
    )

    # Re-login gets new token_version
    new_token = client.post(
        "/api/v1/auth/login",
        json={"username": "analyst6a", "password": "AnalystPass123"},
    ).json()["access_token"]
    assert (
        client.get(
            "/api/v1/screenings", headers={"Authorization": f"Bearer {new_token}"}
        ).status_code
        == 200
    )

    # Deactivate user -> token rejected and login rejected
    deact = client.patch(
        f"/api/v1/admin/users/{analyst.id}/role",
        headers={"Authorization": f"Bearer {admin_token}"},
        json={"is_active": False},
    )
    assert deact.status_code == 200
    assert (
        client.get(
            "/api/v1/screenings", headers={"Authorization": f"Bearer {new_token}"}
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/v1/auth/login",
            json={"username": "analyst6a", "password": "AnalystPass123"},
        ).status_code
        == 401
    )


def test_non_destructive_token_version_migration(tmp_path, monkeypatch):
    import backend.app.database as db_mod

    legacy_db = tmp_path / "legacy_users.db"
    legacy_engine = create_engine(
        f"sqlite:///{legacy_db.as_posix()}", connect_args={"check_same_thread": False}
    )
    with legacy_engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE users (id INTEGER PRIMARY KEY, username VARCHAR(50) UNIQUE, "
                "email VARCHAR(255) UNIQUE, name VARCHAR(120), role VARCHAR(32) NOT NULL, "
                "password_hash VARCHAR(255) NOT NULL, is_active BOOLEAN, created_at DATETIME, updated_at DATETIME)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO users (id, username, email, name, role, password_hash, is_active) "
                "VALUES (1, 'legacy_u', 'legacy@shieldx.io', 'Legacy User', 'Analyst', 'hash', 1)"
            )
        )

    monkeypatch.setattr(db_mod, "engine", legacy_engine)
    db_mod.init_db()

    with legacy_engine.connect() as conn:
        row = conn.execute(
            text("SELECT username, token_version FROM users WHERE id = 1")
        ).fetchone()
        assert row is not None
        assert row[0] == "legacy_u"
        assert row[1] == 1
        rt_table = conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table' AND name='revoked_tokens'")
        ).fetchone()
        assert rt_table is not None

    legacy_engine.dispose()


def test_cors_trusted_and_untrusted_origins(monkeypatch):
    # Default local development origins
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    assert get_allowed_origins() == ["http://localhost:8000", "http://127.0.0.1:8000"]

    # Wildcard '*' is stripped and never returned
    monkeypatch.setenv("ALLOWED_ORIGINS", "*")
    assert get_allowed_origins() == ["http://localhost:8000", "http://127.0.0.1:8000"]

    # Explicit production origins
    monkeypatch.setenv("ALLOWED_ORIGINS", "https://shieldx.gov.in, https://review.shieldx.gov.in/")
    assert get_allowed_origins() == ["https://shieldx.gov.in", "https://review.shieldx.gov.in"]

    # Verify middleware behavior on FastAPI app
    client = TestClient(app)
    trusted_resp = client.options(
        "/health",
        headers={
            "Origin": "http://localhost:8000",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert trusted_resp.headers.get("access-control-allow-origin") == "http://localhost:8000"

    untrusted_resp = client.options(
        "/health",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert "access-control-allow-origin" not in untrusted_resp.headers
