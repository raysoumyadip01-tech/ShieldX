import importlib
import os
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import create_access_token, hash_password
from backend.app.database import Base, get_db, init_db
from backend.app.main import app
from backend.app.models import ReviewDecision, Screening, User


@pytest.fixture()
def test_env(tmp_path):
    """Isolated SQLite database and TestClient per test."""
    db_path = tmp_path / "test_shieldx.db"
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
    reviewer = User(
        username="reviewer1",
        email="reviewer1@shieldx.io",
        name="Lena Fischer",
        role="Reviewer",
        password_hash=hash_password("reviewer123"),
        is_active=True,
    )
    admin = User(
        username="admin1",
        email="admin1@shieldx.io",
        name="Admin User",
        role="Administrator",
        password_hash=hash_password("admin123"),
        is_active=True,
    )
    analyst_a = User(
        username="analyst_a",
        email="analyst_a@shieldx.io",
        name="Analyst A",
        role="Analyst",
        password_hash=hash_password("analyst123"),
        is_active=True,
    )
    analyst_b = User(
        username="analyst_b",
        email="analyst_b@shieldx.io",
        name="Analyst B",
        role="Analyst",
        password_hash=hash_password("analyst123"),
        is_active=True,
    )
    auditor = User(
        username="auditor1",
        email="auditor1@shieldx.io",
        name="Auditor User",
        role="Auditor",
        password_hash=hash_password("auditor123"),
        is_active=True,
    )
    db.add_all([reviewer, admin, analyst_a, analyst_b, auditor])
    db.commit()
    for u in (reviewer, admin, analyst_a, analyst_b, auditor):
        db.refresh(u)

    case_a = Screening(
        request_id=str(uuid.uuid4()),
        filename="passport_a.jpg",
        risk_score=12,
        classification="LOW_RISK",
        document_hash="hash_a",
        submitted_by_user_id=analyst_a.id,
        review_status="Pending Review",
    )
    case_b = Screening(
        request_id=str(uuid.uuid4()),
        filename="passport_b.jpg",
        risk_score=82,
        classification="HIGH_RISK",
        document_hash="hash_b",
        submitted_by_user_id=analyst_b.id,
        review_status="Pending Review",
    )
    db.add_all([case_a, case_b])
    db.commit()
    db.refresh(case_a)
    db.refresh(case_b)
    db.close()

    client = TestClient(app)
    yield {
        "client": client,
        "db_url": db_url,
        "engine": engine,
        "SessionLocal": TestingSessionLocal,
        "users": {
            "reviewer": reviewer,
            "admin": admin,
            "analyst_a": analyst_a,
            "analyst_b": analyst_b,
            "auditor": auditor,
        },
        "cases": {
            "case_a": case_a,
            "case_b": case_b,
        },
    }

    app.dependency_overrides.clear()
    engine.dispose()


def _auth_header(user: User) -> dict[str, str]:
    token = create_access_token(user_id=user.id, username=user.username, role=user.role)
    return {"Authorization": f"Bearer {token}"}


def test_reviewer_can_approve_reject_and_request_further_verification(test_env):
    client = test_env["client"]
    reviewer = test_env["users"]["reviewer"]
    admin = test_env["users"]["admin"]
    case_a = test_env["cases"]["case_a"]
    case_b = test_env["cases"]["case_b"]

    # Requires Further Verification
    resp1 = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(reviewer),
        json={"decision": "Requires Further Verification", "reason": "Need secondary address check."},
    )
    assert resp1.status_code == 200
    body1 = resp1.json()
    assert body1["review_status"] == "Requires Further Verification"
    assert body1["reviewed_by_user_id"] == reviewer.id
    assert body1["reviewed_by_name"] == reviewer.name
    assert body1["review_reason"] == "Need secondary address check."
    assert body1["reviewed_at"] is not None

    # Approved
    resp2 = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(reviewer),
        json={"decision": "Approved", "reason": "Secondary check verified."},
    )
    assert resp2.status_code == 200
    assert resp2.json()["review_status"] == "Approved"

    # Rejected by Admin on case_b
    resp3 = client.post(
        f"/api/v1/screenings/{case_b.request_id}/review",
        headers=_auth_header(admin),
        json={"decision": "Rejected", "reason": "Tampered MRZ detected."},
    )
    assert resp3.status_code == 200
    assert resp3.json()["review_status"] == "Rejected"
    assert resp3.json()["reviewed_by_user_id"] == admin.id


def test_review_requires_valid_reason_and_decision(test_env):
    client = test_env["client"]
    reviewer = test_env["users"]["reviewer"]
    case_a = test_env["cases"]["case_a"]

    bad_reason = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(reviewer),
        json={"decision": "Approved", "reason": "ok"},
    )
    assert bad_reason.status_code == 400

    bad_decision = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(reviewer),
        json={"decision": "AutoApproved", "reason": "Valid length reason."},
    )
    assert bad_decision.status_code == 400


def test_analyst_cannot_record_decisions(test_env):
    client = test_env["client"]
    analyst_a = test_env["users"]["analyst_a"]
    case_a = test_env["cases"]["case_a"]

    resp = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(analyst_a),
        json={"decision": "Approved", "reason": "Analyst trying to approve own case."},
    )
    assert resp.status_code == 403


def test_auditor_cannot_record_decisions(test_env):
    client = test_env["client"]
    auditor = test_env["users"]["auditor"]
    case_a = test_env["cases"]["case_a"]

    resp = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(auditor),
        json={"decision": "Rejected", "reason": "Auditor trying to reject."},
    )
    assert resp.status_code == 403


def test_unauthorized_requests_rejected(test_env):
    client = test_env["client"]
    case_a = test_env["cases"]["case_a"]

    no_auth = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        json={"decision": "Approved", "reason": "No token."},
    )
    assert no_auth.status_code in (401, 403)

    bad_auth = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers={"Authorization": "Bearer invalid.jwt.token"},
        json={"decision": "Approved", "reason": "Invalid token."},
    )
    assert bad_auth.status_code == 401


def test_decisions_survive_application_restart_and_history_preserved(test_env):
    client = test_env["client"]
    reviewer = test_env["users"]["reviewer"]
    admin = test_env["users"]["admin"]
    case_a = test_env["cases"]["case_a"]
    db_url = test_env["db_url"]

    # First decision
    r1 = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(reviewer),
        json={"decision": "Requires Further Verification", "reason": "Initial escalation."},
    )
    assert r1.status_code == 200

    # Duplicate identical decision is blocked
    dup = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(reviewer),
        json={"decision": "Requires Further Verification", "reason": "Initial escalation."},
    )
    assert dup.status_code == 409

    # Re-review / reopen with new decision
    r2 = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(admin),
        json={"decision": "Approved", "reason": "Verified original document."},
    )
    assert r2.status_code == 200

    # Duplicate Approved is blocked
    dup_approved = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(admin),
        json={"decision": "Approved", "reason": "Second approve."},
    )
    assert dup_approved.status_code == 409

    # Simulate application restart: dispose old engine, create fresh engine & sessionmaker
    test_env["engine"].dispose()
    restarted_engine = create_engine(db_url, connect_args={"check_same_thread": False})
    RestartedSession = sessionmaker(bind=restarted_engine, autocommit=False, autoflush=False)

    def override_restarted_db():
        db = RestartedSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_restarted_db
    restarted_client = TestClient(app)

    detail = restarted_client.get(
        f"/api/v1/screenings/{case_a.request_id}",
        headers=_auth_header(reviewer),
    )
    assert detail.status_code == 200
    data = detail.json()
    assert data["review_status"] == "Approved"
    assert data["reviewed_by_name"] == admin.name
    assert data["review_reason"] == "Verified original document."
    assert len(data["review_history"]) == 2
    assert data["review_history"][0]["decision"] == "Approved"
    assert data["review_history"][0]["previous_status"] == "Requires Further Verification"
    assert data["review_history"][1]["decision"] == "Requires Further Verification"
    assert data["review_history"][1]["previous_status"] == "Pending Review"

    reviews_resp = restarted_client.get(
        f"/api/v1/screenings/{case_a.request_id}/reviews",
        headers=_auth_header(reviewer),
    )
    assert reviews_resp.status_code == 200
    assert len(reviews_resp.json()["review_history"]) == 2

    restarted_engine.dispose()


def test_case_ownership_enforced(test_env):
    client = test_env["client"]
    analyst_a = test_env["users"]["analyst_a"]
    reviewer = test_env["users"]["reviewer"]
    auditor = test_env["users"]["auditor"]
    case_a = test_env["cases"]["case_a"]
    case_b = test_env["cases"]["case_b"]

    # Analyst A sees only their own case in list
    list_a = client.get("/api/v1/screenings", headers=_auth_header(analyst_a))
    assert list_a.status_code == 200
    ids_a = {item["request_id"] for item in list_a.json()}
    assert case_a.request_id in ids_a
    assert case_b.request_id not in ids_a

    # Analyst A can view case_a, forbidden on case_b
    assert client.get(f"/api/v1/screenings/{case_a.request_id}", headers=_auth_header(analyst_a)).status_code == 200
    assert client.get(f"/api/v1/screenings/{case_b.request_id}", headers=_auth_header(analyst_a)).status_code == 403
    assert client.get(f"/api/v1/screenings/{case_b.request_id}/reviews", headers=_auth_header(analyst_a)).status_code == 403

    # Reviewer and Auditor can view both
    assert client.get(f"/api/v1/screenings/{case_b.request_id}", headers=_auth_header(reviewer)).status_code == 200
    assert client.get(f"/api/v1/screenings/{case_b.request_id}", headers=_auth_header(auditor)).status_code == 200


def test_ai_risk_score_never_auto_approves_and_frontend_reviewer_id_ignored(test_env):
    client = test_env["client"]
    reviewer = test_env["users"]["reviewer"]
    analyst_a = test_env["users"]["analyst_a"]
    case_a = test_env["cases"]["case_a"]  # risk_score=12, classification=LOW_RISK

    detail = client.get(
        f"/api/v1/screenings/{case_a.request_id}",
        headers=_auth_header(reviewer),
    )
    assert detail.status_code == 200
    assert detail.json()["risk_score"] == 12
    assert detail.json()["classification"] == "LOW_RISK"
    assert detail.json()["review_status"] == "Pending Review"

    # Attempt to spoof reviewer_id / role in payload; backend must use DB-backed current_user
    resp = client.post(
        f"/api/v1/screenings/{case_a.request_id}/review",
        headers=_auth_header(reviewer),
        json={
            "decision": "Approved",
            "reason": "Human verified document.",
            "reviewer_id": analyst_a.id,
            "role": "Administrator",
        },
    )
    assert resp.status_code == 200
    assert resp.json()["reviewed_by_user_id"] == reviewer.id
    assert resp.json()["decision_entry"]["reviewer_id"] == reviewer.id
    assert resp.json()["decision_entry"]["reviewer_role"] == "Reviewer"


def test_non_destructive_migration_preserves_existing_screenings(tmp_path, monkeypatch):
    import backend.app.database as db_mod

    legacy_db = tmp_path / "legacy_shieldx.db"
    legacy_url = f"sqlite:///{legacy_db.as_posix()}"
    legacy_engine = create_engine(legacy_url, connect_args={"check_same_thread": False})

    # Create legacy users and screenings tables without Phase 4 review columns
    with legacy_engine.begin() as conn:
        conn.execute(
            text(
                "CREATE TABLE users (id INTEGER PRIMARY KEY, username VARCHAR(50) UNIQUE, email VARCHAR(255) UNIQUE, "
                "name VARCHAR(120), role VARCHAR(32) NOT NULL, password_hash VARCHAR(255) NOT NULL, "
                "is_active BOOLEAN, created_at DATETIME, updated_at DATETIME)"
            )
        )
        conn.execute(
            text(
                "CREATE TABLE screenings (id INTEGER PRIMARY KEY, request_id VARCHAR(64) UNIQUE, "
                "filename VARCHAR(255), risk_score INTEGER, classification VARCHAR(32), "
                "document_hash VARCHAR(64), ocr_confidence FLOAT, face_similarity FLOAT, "
                "anomaly_score FLOAT, verification_data JSON, created_at DATETIME)"
            )
        )
        conn.execute(
            text(
                "INSERT INTO screenings (id, request_id, filename, risk_score, classification) "
                "VALUES (1, 'legacy-req-1', 'legacy.jpg', 25, 'LOW_RISK')"
            )
        )

    monkeypatch.setattr(db_mod, "engine", legacy_engine)
    db_mod.init_db()

    with legacy_engine.connect() as conn:
        row = conn.execute(
            text("SELECT request_id, filename, risk_score, review_status FROM screenings WHERE request_id = 'legacy-req-1'")
        ).fetchone()
        assert row is not None
        assert row[0] == "legacy-req-1"
        assert row[1] == "legacy.jpg"
        assert row[2] == 25
        assert row[3] == "Pending Review"

        tables = conn.execute(
            text("SELECT name FROM sqlite_master WHERE type='table' AND name='review_decisions'")
        ).fetchone()
        assert tables is not None

    legacy_engine.dispose()
