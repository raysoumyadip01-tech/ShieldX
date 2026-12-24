import uuid
from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.audit import AuditLog
from backend.app.audit_service import create_audit_event
from backend.app.audit_verify import verify_audit_chain
from backend.app.core.security import create_access_token, hash_password
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import Screening, User


@pytest.fixture()
def audit_env(tmp_path):
    db_path = tmp_path / "test_audit_shieldx.db"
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
        username="admin_audit",
        email="admin_audit@shieldx.io",
        name="Admin Audit",
        role="Administrator",
        password_hash=hash_password("admin1234"),
        is_active=True,
    )
    auditor = User(
        username="auditor_audit",
        email="auditor_audit@shieldx.io",
        name="Marcus Lee",
        role="Auditor",
        password_hash=hash_password("auditor1234"),
        is_active=True,
    )
    reviewer = User(
        username="reviewer_audit",
        email="reviewer_audit@shieldx.io",
        name="Lena Fischer",
        role="Reviewer",
        password_hash=hash_password("reviewer1234"),
        is_active=True,
    )
    analyst = User(
        username="analyst_audit",
        email="analyst_audit@shieldx.io",
        name="Analyst Audit",
        role="Analyst",
        password_hash=hash_password("analyst1234"),
        is_active=True,
    )
    db.add_all([admin, auditor, reviewer, analyst])
    db.commit()
    for u in (admin, auditor, reviewer, analyst):
        db.refresh(u)

    case1 = Screening(
        request_id=str(uuid.uuid4()),
        filename="id_front.jpg",
        risk_score=35,
        classification="REVIEW_REQUIRED",
        document_hash="doc_hash_123",
        submitted_by_user_id=analyst.id,
        review_status="Pending Review",
    )
    db.add(case1)
    db.commit()
    db.refresh(case1)
    db.close()

    client = TestClient(app)
    yield {
        "client": client,
        "db_url": db_url,
        "engine": engine,
        "SessionLocal": TestingSessionLocal,
        "users": {
            "admin": admin,
            "auditor": auditor,
            "reviewer": reviewer,
            "analyst": analyst,
        },
        "case1": case1,
    }

    app.dependency_overrides.clear()
    engine.dispose()


def _auth(user: User) -> dict[str, str]:
    token = create_access_token(user_id=user.id, username=user.username, role=user.role)
    return {"Authorization": f"Bearer {token}"}


def test_login_logout_review_and_admin_events_recorded_with_integrity(audit_env):
    client = audit_env["client"]
    admin = audit_env["users"]["admin"]
    auditor = audit_env["users"]["auditor"]
    reviewer = audit_env["users"]["reviewer"]
    case1 = audit_env["case1"]

    # Failed login
    bad_login = client.post(
        "/api/v1/auth/login",
        json={"username": "reviewer_audit", "password": "wrongpassword"},
    )
    assert bad_login.status_code == 401

    # Successful login
    ok_login = client.post(
        "/api/v1/auth/login",
        json={"username": "reviewer_audit", "password": "reviewer1234"},
    )
    assert ok_login.status_code == 200
    reviewer_token = ok_login.json()["access_token"]

    # Review decision (server derives actor from token, ignores any spoofed fields)
    rev_resp = client.post(
        f"/api/v1/screenings/{case1.request_id}/review",
        headers={"Authorization": f"Bearer {reviewer_token}"},
        json={"decision": "Approved", "reason": "Verified ID hologram.", "actor_id": "9999"},
    )
    assert rev_resp.status_code == 200

    # Logout
    logout_resp = client.post(
        "/api/v1/auth/logout",
        headers={"Authorization": f"Bearer {reviewer_token}"},
    )
    assert logout_resp.status_code == 200

    # Admin creates a user and updates role
    create_u = client.post(
        "/api/v1/admin/users",
        headers=_auth(admin),
        json={
            "username": "new_analyst",
            "email": "new_analyst@shieldx.io",
            "name": "New Analyst",
            "role": "Analyst",
            "password": "StrongPassword99",
        },
    )
    assert create_u.status_code == 201
    new_user_id = create_u.json()["id"]

    upd_u = client.patch(
        f"/api/v1/admin/users/{new_user_id}/role",
        headers=_auth(admin),
        json={"role": "Reviewer"},
    )
    assert upd_u.status_code == 200

    # Auditor fetches logs and verifies hash chain
    logs_resp = client.get("/api/v1/audit/logs", headers=_auth(auditor))
    assert logs_resp.status_code == 200
    data = logs_resp.json()
    actions = [item["action"] for item in data["items"]]
    assert "USER_LOGIN_FAILED" in actions
    assert "USER_LOGIN" in actions
    assert "CASE_REVIEW_DECISION" in actions
    assert "USER_LOGOUT" in actions
    assert "USER_CREATED" in actions
    assert "USER_ROLE_UPDATED" in actions

    # Ensure reviewer decision attribution is strictly the authenticated reviewer
    decision_item = next(i for i in data["items"] if i["action"] == "CASE_REVIEW_DECISION")
    assert decision_item["actor_id"] == str(reviewer.id)
    assert decision_item["actor_role"] == "Reviewer"
    assert decision_item["request_id"] == case1.request_id
    assert decision_item["result"] == "Approved"

    # Verify hash-chain integrity via API
    verify_resp = client.get("/api/v1/audit/verify", headers=_auth(auditor))
    assert verify_resp.status_code == 200
    assert verify_resp.json()["verified"] is True
    assert verify_resp.json()["total_events"] == data["total"]


def test_role_restrictions_and_readonly_auditor(audit_env):
    client = audit_env["client"]
    analyst = audit_env["users"]["analyst"]
    reviewer = audit_env["users"]["reviewer"]
    auditor = audit_env["users"]["auditor"]
    case1 = audit_env["case1"]

    # Unauthenticated rejected
    assert client.get("/api/v1/audit/logs").status_code in (401, 403)
    assert client.get("/api/v1/audit/verify").status_code in (401, 403)

    # Analyst and Reviewer cannot read global audit logs or verify endpoint
    assert client.get("/api/v1/audit/logs", headers=_auth(analyst)).status_code == 403
    assert client.get("/api/v1/audit/logs", headers=_auth(reviewer)).status_code == 403
    assert client.get("/api/v1/audit/verify", headers=_auth(analyst)).status_code == 403
    assert client.get("/api/v1/audit/verify", headers=_auth(reviewer)).status_code == 403

    # Auditor cannot mutate audit logs (no write endpoints exist)
    assert client.post("/api/v1/audit/logs", headers=_auth(auditor), json={}).status_code == 405
    assert client.delete("/api/v1/audit/logs", headers=_auth(auditor)).status_code == 405

    # Auditor cannot create users, update roles, or submit review decisions
    assert client.post(
        f"/api/v1/screenings/{case1.request_id}/review",
        headers=_auth(auditor),
        json={"decision": "Approved", "reason": "Auditor cannot decide."},
    ).status_code == 403
    assert client.post(
        "/api/v1/admin/users",
        headers=_auth(auditor),
        json={
            "username": "x",
            "email": "x@x.io",
            "name": "X",
            "role": "Analyst",
            "password": "password123",
        },
    ).status_code == 403


def test_pagination_filtering_and_date_range(audit_env):
    client = audit_env["client"]
    auditor = audit_env["users"]["auditor"]
    SessionLocal = audit_env["SessionLocal"]

    # Create 30 audit events across two actions and roles
    db = SessionLocal()
    for idx in range(30):
        create_audit_event(
            db,
            action="USER_LOGIN" if idx % 2 == 0 else "DOCUMENT_SCREENING",
            result="SUCCESS" if idx % 3 != 0 else "HIGH_RISK",
            request_id=f"req-{idx}" if idx % 2 == 1 else None,
            actor_id=str(auditor.id),
            actor_role="Auditor" if idx % 2 == 0 else "Analyst",
            details=f"seq={idx}",
        )
    db.commit()
    db.close()

    # Pagination page 1 & page 2
    p1 = client.get("/api/v1/audit/logs?page=1&page_size=10", headers=_auth(auditor))
    assert p1.status_code == 200
    d1 = p1.json()
    assert len(d1["items"]) == 10
    assert d1["total"] == 30
    assert d1["total_pages"] == 3

    p2 = client.get("/api/v1/audit/logs?page=2&page_size=10", headers=_auth(auditor))
    assert p2.status_code == 200
    d2 = p2.json()
    assert len(d2["items"]) == 10
    assert {i["event_id"] for i in d1["items"]}.isdisjoint({i["event_id"] for i in d2["items"]})

    # Action + role + search filtering
    filtered = client.get(
        "/api/v1/audit/logs?action=DOCUMENT_SCREENING&actor_role=Analyst&q=req-15",
        headers=_auth(auditor),
    )
    assert filtered.status_code == 200
    assert filtered.json()["total"] == 1
    assert filtered.json()["items"][0]["request_id"] == "req-15"

    # Date-range filtering (today includes all; future date returns 0)
    today_str = datetime.now(timezone.utc).date().isoformat()
    future_str = (datetime.now(timezone.utc).date() + timedelta(days=5)).isoformat()

    in_range = client.get(
        f"/api/v1/audit/logs?date_from={today_str}&date_to={today_str}",
        headers=_auth(auditor),
    )
    assert in_range.status_code == 200
    assert in_range.json()["total"] == 30

    out_range = client.get(
        f"/api/v1/audit/logs?date_from={future_str}",
        headers=_auth(auditor),
    )
    assert out_range.status_code == 200
    assert out_range.json()["total"] == 0


def test_sensitive_data_excluded_from_audit_logs(audit_env):
    client = audit_env["client"]
    admin = audit_env["users"]["admin"]
    auditor = audit_env["users"]["auditor"]
    SessionLocal = audit_env["SessionLocal"]

    # Create user with a distinctive password
    resp = client.post(
        "/api/v1/admin/users",
        headers=_auth(admin),
        json={
            "username": "secret_user",
            "email": "secret@shieldx.io",
            "name": "Secret User",
            "role": "Analyst",
            "password": "UltraSecretPassword123!",
        },
    )
    assert resp.status_code == 201

    # Also test sanitizer on direct create_audit_event
    db = SessionLocal()
    create_audit_event(
        db,
        action="SYSTEM_CHECK",
        result="SUCCESS",
        actor_id=str(admin.id),
        actor_role="Administrator",
        details="password=PlaintextPass;api_key=sk-123456;token=jwt.abc.xyz;safe=ok",
    )
    db.commit()
    db.close()

    logs_resp = client.get("/api/v1/audit/logs", headers=_auth(auditor))
    assert logs_resp.status_code == 200
    serialized = str(logs_resp.json())
    assert "UltraSecretPassword123!" not in serialized
    assert "PlaintextPass" not in serialized
    assert "sk-123456" not in serialized
    assert "jwt.abc.xyz" not in serialized
    assert "[REDACTED]" in serialized
    assert "safe=ok" in serialized


def test_audit_logs_and_integrity_survive_restart(audit_env):
    client = audit_env["client"]
    auditor = audit_env["users"]["auditor"]
    db_url = audit_env["db_url"]

    login_resp = client.post(
        "/api/v1/auth/login",
        json={"username": "auditor_audit", "password": "auditor1234"},
    )
    assert login_resp.status_code == 200

    # Simulate restart
    audit_env["engine"].dispose()
    restarted_engine = create_engine(db_url, connect_args={"check_same_thread": False})
    RestartedSession = sessionmaker(
        bind=restarted_engine, autocommit=False, autoflush=False, expire_on_commit=False
    )

    def override_restarted_db():
        db = RestartedSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_restarted_db
    restarted_client = TestClient(app)

    logs_resp = restarted_client.get("/api/v1/audit/logs", headers=_auth(auditor))
    assert logs_resp.status_code == 200
    assert logs_resp.json()["total"] >= 1
    assert logs_resp.json()["items"][0]["action"] == "USER_LOGIN"

    verify_resp = restarted_client.get("/api/v1/audit/verify", headers=_auth(auditor))
    assert verify_resp.status_code == 200
    assert verify_resp.json()["verified"] is True

    restarted_engine.dispose()
