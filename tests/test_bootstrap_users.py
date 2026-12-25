import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.audit_verify import verify_audit_chain
from backend.app.bootstrap_users import bootstrap_role_users, main as bootstrap_main
from backend.app.core.security import hash_password, verify_password
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import Screening, User
from backend.app.rbac import Role


@pytest.fixture()
def bootstrap_env(tmp_path):
    db_path = tmp_path / "test_bootstrap.db"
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
    yield {
        "engine": engine,
        "SessionLocal": TestingSessionLocal,
        "client": TestClient(app),
        "creds_file": tmp_path / "creds.txt",
    }
    app.dependency_overrides.clear()
    engine.dispose()


def test_bootstrap_refuses_without_both_authorization_checks(bootstrap_env, monkeypatch):
    SessionLocal = bootstrap_env["SessionLocal"]
    creds_file = bootstrap_env["creds_file"]

    monkeypatch.delenv("ENABLE_ONE_TIME_BOOTSTRAP", raising=False)
    with pytest.raises(PermissionError):
        bootstrap_role_users(
            confirm_bootstrap=True,
            output_file=creds_file,
            session_factory=SessionLocal,
            run_init_db=False,
        )

    monkeypatch.setenv("ENABLE_ONE_TIME_BOOTSTRAP", "true")
    with pytest.raises(PermissionError):
        bootstrap_role_users(
            confirm_bootstrap=False,
            output_file=creds_file,
            session_factory=SessionLocal,
            run_init_db=False,
        )

    db = SessionLocal()
    assert db.query(User).count() == 0
    db.close()


def test_bootstrap_creates_four_roles_authenticates_and_preserves_rbac(
    bootstrap_env, monkeypatch, capsys
):
    SessionLocal = bootstrap_env["SessionLocal"]
    client = bootstrap_env["client"]
    creds_file = bootstrap_env["creds_file"]

    monkeypatch.setenv("ENABLE_ONE_TIME_BOOTSTRAP", "true")
    for var in (
        "BOOTSTRAP_ADMIN_PASSWORD",
        "BOOTSTRAP_ANALYST_PASSWORD",
        "BOOTSTRAP_REVIEWER_PASSWORD",
        "BOOTSTRAP_AUDITOR_PASSWORD",
    ):
        monkeypatch.delenv(var, raising=False)

    summary = bootstrap_role_users(
        confirm_bootstrap=True,
        output_file=creds_file,
        session_factory=SessionLocal,
        run_init_db=False,
    )
    assert len(summary["created"]) == 4
    assert summary["skipped"] == []
    assert creds_file.exists()

    # Parse generated passwords from the 0600 file and verify they are unique
    creds_text = creds_file.read_text(encoding="utf-8")
    parsed_pws: dict[str, str] = {}
    for line in creds_text.splitlines():
        if " | username=" in line:
            parts = dict(
                seg.split("=", 1) for seg in line.split(" | ")[1:]
            )
            parsed_pws[parts["username"]] = parts["password"]

    assert set(parsed_pws.keys()) == {"admin", "analyst", "reviewer", "auditor"}
    assert len(set(parsed_pws.values())) == 4  # all unique

    # Verify DB rows and Argon2 hashes
    db = SessionLocal()
    users = {u.username: u for u in db.query(User).all()}
    assert users["admin"].role == Role.ADMINISTRATOR.value
    assert users["analyst"].role == Role.ANALYST.value
    assert users["reviewer"].role == Role.REVIEWER.value
    assert users["auditor"].role == Role.AUDITOR.value
    for uname, pw in parsed_pws.items():
        assert verify_password(pw, users[uname].password_hash)
    assert verify_audit_chain(db=db) is True
    db.close()

    # Authenticate via /api/v1/auth/login and verify RBAC boundaries
    tokens: dict[str, str] = {}
    for uname, pw in parsed_pws.items():
        resp = client.post(
            "/api/v1/auth/login",
            json={"username": uname, "password": pw},
        )
        assert resp.status_code == 200
        tokens[uname] = resp.json()["access_token"]

    assert (
        client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {tokens['admin']}"},
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/api/v1/admin/users",
            headers={"Authorization": f"Bearer {tokens['analyst']}"},
        ).status_code
        == 403
    )
    assert (
        client.get(
            "/api/v1/audit/logs",
            headers={"Authorization": f"Bearer {tokens['auditor']}"},
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/api/v1/audit/logs",
            headers={"Authorization": f"Bearer {tokens['reviewer']}"},
        ).status_code
        == 403
    )

    # Ensure passwords are not printed by CLI wrapper
    captured = capsys.readouterr()
    for pw in parsed_pws.values():
        assert pw not in captured.out
        assert pw not in captured.err


def test_bootstrap_idempotent_never_overwrites_existing_users_or_data(
    bootstrap_env, monkeypatch
):
    SessionLocal = bootstrap_env["SessionLocal"]
    creds_file = bootstrap_env["creds_file"]

    db = SessionLocal()
    existing_admin = User(
        username="admin",
        email="custom_admin@shieldx.io",
        name="Existing Admin",
        role=Role.ADMINISTRATOR.value,
        password_hash=hash_password("ExistingAdminPw99!"),
        is_active=True,
    )
    existing_screening = Screening(
        request_id=str(uuid.uuid4()),
        filename="existing.png",
        risk_score=10,
        classification="LOW_RISK",
        review_status="Pending Review",
    )
    db.add_all([existing_admin, existing_screening])
    db.commit()
    db.close()

    monkeypatch.setenv("ENABLE_ONE_TIME_BOOTSTRAP", "true")

    # First run creates only the 3 missing roles and skips admin
    s1 = bootstrap_role_users(
        confirm_bootstrap=True,
        output_file=creds_file,
        session_factory=SessionLocal,
        run_init_db=False,
    )
    assert [x["username"] for x in s1["created"]] == ["analyst", "reviewer", "auditor"]
    assert [x["username"] for x in s1["skipped"]] == ["admin"]

    # Second run skips all 4 and creates 0
    s2 = bootstrap_role_users(
        confirm_bootstrap=True,
        output_file=creds_file,
        session_factory=SessionLocal,
        run_init_db=False,
    )
    assert s2["created"] == []
    assert len(s2["skipped"]) == 4

    # Existing admin password & existing screening preserved
    db = SessionLocal()
    admin_row = db.query(User).filter(User.username == "admin").first()
    assert admin_row is not None
    assert admin_row.email == "custom_admin@shieldx.io"
    assert verify_password("ExistingAdminPw99!", admin_row.password_hash)
    assert db.query(Screening).count() == 1
    assert verify_audit_chain(db=db) is True
    db.close()


def test_bootstrap_rolls_back_if_credentials_file_write_fails(
    bootstrap_env, monkeypatch
):
    import backend.app.bootstrap_users as boot_mod

    SessionLocal = bootstrap_env["SessionLocal"]
    creds_file = bootstrap_env["creds_file"]
    monkeypatch.setenv("ENABLE_ONE_TIME_BOOTSTRAP", "true")

    def _fail_write(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(boot_mod, "_write_credentials_file", _fail_write)

    with pytest.raises(OSError, match="simulated disk full"):
        bootstrap_role_users(
            confirm_bootstrap=True,
            output_file=creds_file,
            session_factory=SessionLocal,
            run_init_db=False,
        )

    # No users or audit events may be committed when credential file write fails
    db = SessionLocal()
    assert db.query(User).count() == 0
    db.close()
    assert not creds_file.exists()


def test_bootstrap_email_collision_skips_without_overwrite(
    bootstrap_env, monkeypatch
):
    SessionLocal = bootstrap_env["SessionLocal"]
    creds_file = bootstrap_env["creds_file"]

    db = SessionLocal()
    # Different username, but matching email 'reviewer@shieldx.local'
    db.add(
        User(
            username="custom_rev",
            email="reviewer@shieldx.local",
            name="Custom Reviewer",
            role=Role.REVIEWER.value,
            password_hash=hash_password("KeepExistingPw123!"),
            is_active=True,
        )
    )
    db.commit()
    db.close()

    monkeypatch.setenv("ENABLE_ONE_TIME_BOOTSTRAP", "true")
    summary = bootstrap_role_users(
        confirm_bootstrap=True,
        output_file=creds_file,
        session_factory=SessionLocal,
        run_init_db=False,
    )
    assert [x["username"] for x in summary["skipped"]] == ["reviewer"]
    assert set(x["username"] for x in summary["created"]) == {
        "admin",
        "analyst",
        "auditor",
    }

    db = SessionLocal()
    rev = db.query(User).filter(User.email == "reviewer@shieldx.local").first()
    assert rev is not None
    assert rev.username == "custom_rev"
    assert verify_password("KeepExistingPw123!", rev.password_hash)
    assert verify_audit_chain(db=db) is True
    db.close()
