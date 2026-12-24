import uuid

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import create_access_token, hash_password
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import Screening, User


@pytest.fixture()
def isolation_env(tmp_path):
    db_path = tmp_path / "test_phase6b1.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}", connect_args={"check_same_thread": False}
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
        username="admin_6b1",
        email="admin_6b1@shieldx.io",
        name="Admin 6B1",
        role="Administrator",
        password_hash=hash_password("AdminPass123"),
        is_active=True,
    )
    reviewer = User(
        username="reviewer_6b1",
        email="reviewer_6b1@shieldx.io",
        name="Reviewer 6B1",
        role="Reviewer",
        password_hash=hash_password("ReviewerPass123"),
        is_active=True,
    )
    auditor = User(
        username="auditor_6b1",
        email="auditor_6b1@shieldx.io",
        name="Auditor 6B1",
        role="Auditor",
        password_hash=hash_password("AuditorPass123"),
        is_active=True,
    )
    analyst_a = User(
        username="analyst_a_6b1",
        email="analyst_a_6b1@shieldx.io",
        name="Analyst A",
        role="Analyst",
        password_hash=hash_password("AnalystPass123"),
        is_active=True,
    )
    analyst_b = User(
        username="analyst_b_6b1",
        email="analyst_b_6b1@shieldx.io",
        name="Analyst B",
        role="Analyst",
        password_hash=hash_password("AnalystPass123"),
        is_active=True,
    )
    db.add_all([admin, reviewer, auditor, analyst_a, analyst_b])
    db.commit()
    for u in (admin, reviewer, auditor, analyst_a, analyst_b):
        db.refresh(u)

    # Analyst A: 1 low_risk (20), 1 review_required (50) -> total=2
    case_a1 = Screening(
        request_id=str(uuid.uuid4()),
        filename="a1.jpg",
        risk_score=20,
        classification="LOW_RISK",
        submitted_by_user_id=analyst_a.id,
        review_status="Pending Review",
    )
    case_a2 = Screening(
        request_id=str(uuid.uuid4()),
        filename="a2.jpg",
        risk_score=50,
        classification="REVIEW_REQUIRED",
        submitted_by_user_id=analyst_a.id,
        review_status="Pending Review",
    )
    # Analyst B: 2 high_risk (85, 92), 1 low_risk (10) -> total=3
    case_b1 = Screening(
        request_id=str(uuid.uuid4()),
        filename="b1.jpg",
        risk_score=85,
        classification="HIGH_RISK",
        submitted_by_user_id=analyst_b.id,
        review_status="Pending Review",
    )
    case_b2 = Screening(
        request_id=str(uuid.uuid4()),
        filename="b2.jpg",
        risk_score=92,
        classification="HIGH_RISK",
        submitted_by_user_id=analyst_b.id,
        review_status="Pending Review",
    )
    case_b3 = Screening(
        request_id=str(uuid.uuid4()),
        filename="b3.jpg",
        risk_score=10,
        classification="LOW_RISK",
        submitted_by_user_id=analyst_b.id,
        review_status="Pending Review",
    )
    db.add_all([case_a1, case_a2, case_b1, case_b2, case_b3])
    db.commit()
    for c in (case_a1, case_a2, case_b1, case_b2, case_b3):
        db.refresh(c)
    db.close()

    client = TestClient(app)
    yield {
        "client": client,
        "users": {
            "admin": admin,
            "reviewer": reviewer,
            "auditor": auditor,
            "analyst_a": analyst_a,
            "analyst_b": analyst_b,
        },
        "cases": {
            "a1": case_a1,
            "a2": case_a2,
            "b1": case_b1,
            "b2": case_b2,
            "b3": case_b3,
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


def test_analyst_sees_only_own_dashboard_statistics(isolation_env):
    client = isolation_env["client"]
    analyst_a = isolation_env["users"]["analyst_a"]
    analyst_b = isolation_env["users"]["analyst_b"]

    stats_a = client.get("/api/v1/dashboard/stats", headers=_auth(analyst_a))
    assert stats_a.status_code == 200
    assert stats_a.json() == {
        "total": 2,
        "high_risk": 0,
        "review_required": 1,
        "low_risk": 1,
    }

    stats_b = client.get("/api/v1/dashboard/stats", headers=_auth(analyst_b))
    assert stats_b.status_code == 200
    assert stats_b.json() == {
        "total": 3,
        "high_risk": 2,
        "review_required": 0,
        "low_risk": 1,
    }


def test_analyst_a_cannot_access_analyst_b_cases(isolation_env):
    client = isolation_env["client"]
    analyst_a = isolation_env["users"]["analyst_a"]
    case_a1 = isolation_env["cases"]["a1"]
    case_b1 = isolation_env["cases"]["b1"]

    list_resp = client.get("/api/v1/screenings", headers=_auth(analyst_a))
    assert list_resp.status_code == 200
    returned_ids = {item["request_id"] for item in list_resp.json()}
    assert case_a1.request_id in returned_ids
    assert case_b1.request_id not in returned_ids

    assert (
        client.get(
            f"/api/v1/screenings/{case_b1.request_id}", headers=_auth(analyst_a)
        ).status_code
        == 403
    )
    assert (
        client.get(
            f"/api/v1/screenings/{case_b1.request_id}/reviews", headers=_auth(analyst_a)
        ).status_code
        == 403
    )


def test_admin_reviewer_and_auditor_retain_global_overview(isolation_env):
    client = isolation_env["client"]
    expected_global = {
        "total": 5,
        "high_risk": 2,
        "review_required": 1,
        "low_risk": 2,
    }

    for role_key in ("admin", "reviewer", "auditor"):
        user = isolation_env["users"][role_key]
        resp = client.get("/api/v1/dashboard/stats", headers=_auth(user))
        assert resp.status_code == 200, f"{role_key} failed: {resp.text}"
        assert resp.json() == expected_global

    assert client.get("/api/v1/dashboard/stats").status_code in (401, 403)
