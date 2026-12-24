import json
import re
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import create_access_token, hash_password
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import LearningSample, Screening, User
from backend.app.rbac import ROLE_PERMISSIONS, Role


@pytest.fixture()
def rbac_env(tmp_path):
    db_path = tmp_path / "test_phase6b2.db"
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
        username="admin_6b2",
        email="admin_6b2@shieldx.io",
        name="Admin 6B2",
        role="Administrator",
        password_hash=hash_password("AdminPass123"),
        is_active=True,
    )
    analyst_a = User(
        username="analyst_a_6b2",
        email="analyst_a_6b2@shieldx.io",
        name="Analyst A 6B2",
        role="Analyst",
        password_hash=hash_password("AnalystPass123"),
        is_active=True,
    )
    analyst_b = User(
        username="analyst_b_6b2",
        email="analyst_b_6b2@shieldx.io",
        name="Analyst B 6B2",
        role="Analyst",
        password_hash=hash_password("AnalystPass123"),
        is_active=True,
    )
    reviewer = User(
        username="reviewer_6b2",
        email="reviewer_6b2@shieldx.io",
        name="Reviewer 6B2",
        role="Reviewer",
        password_hash=hash_password("ReviewerPass123"),
        is_active=True,
    )
    auditor = User(
        username="auditor_6b2",
        email="auditor_6b2@shieldx.io",
        name="Auditor 6B2",
        role="Auditor",
        password_hash=hash_password("AuditorPass123"),
        is_active=True,
    )
    db.add_all([admin, analyst_a, analyst_b, reviewer, auditor])
    db.commit()
    for u in (admin, analyst_a, analyst_b, reviewer, auditor):
        db.refresh(u)

    case_a = Screening(
        request_id=str(uuid.uuid4()),
        filename="a.jpg",
        risk_score=25,
        classification="LOW_RISK",
        submitted_by_user_id=analyst_a.id,
        review_status="Pending Review",
    )
    case_b = Screening(
        request_id=str(uuid.uuid4()),
        filename="b.jpg",
        risk_score=75,
        classification="HIGH_RISK",
        submitted_by_user_id=analyst_b.id,
        review_status="Pending Review",
    )
    db.add_all([case_a, case_b])
    db.commit()
    db.refresh(case_a)
    db.refresh(case_b)

    sample = LearningSample(
        screening_id=case_a.id,
        risk_score=25,
        classification="LOW_RISK",
        is_reviewed=False,
    )
    db.add(sample)
    db.commit()
    db.refresh(sample)
    db.close()

    client = TestClient(app)
    yield {
        "client": client,
        "users": {
            "admin": admin,
            "analyst_a": analyst_a,
            "analyst_b": analyst_b,
            "reviewer": reviewer,
            "auditor": auditor,
        },
        "case_a": case_a,
        "case_b": case_b,
        "sample": sample,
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


def test_role_endpoint_matrix(rbac_env):
    client = rbac_env["client"]
    admin = rbac_env["users"]["admin"]
    analyst_a = rbac_env["users"]["analyst_a"]
    reviewer = rbac_env["users"]["reviewer"]
    auditor = rbac_env["users"]["auditor"]
    case_a = rbac_env["case_a"]
    case_b = rbac_env["case_b"]
    sample = rbac_env["sample"]

    # 1. User management (Admin only)
    for denied in (analyst_a, reviewer, auditor):
        assert client.get("/api/v1/admin/users", headers=_auth(denied)).status_code == 403
        assert (
            client.post(
                "/api/v1/admin/users",
                headers=_auth(denied),
                json={
                    "username": "u_x",
                    "email": "u_x@shieldx.io",
                    "name": "U X",
                    "role": "Analyst",
                    "password": "Password123",
                },
            ).status_code
            == 403
        )
        assert (
            client.patch(
                f"/api/v1/admin/users/{analyst_a.id}/role",
                headers=_auth(denied),
                json={"role": "Reviewer"},
            ).status_code
            == 403
        )
        assert (
            client.post("/api/v1/admin/tokens/cleanup", headers=_auth(denied)).status_code
            == 403
        )

    assert client.get("/api/v1/admin/users", headers=_auth(admin)).status_code == 200
    assert client.post("/api/v1/admin/tokens/cleanup", headers=_auth(admin)).status_code == 200

    # 2. Audit endpoints (Admin & Auditor read-only; Analyst & Reviewer denied)
    for allowed in (admin, auditor):
        assert client.get("/api/v1/audit/logs", headers=_auth(allowed)).status_code == 200
        assert client.get("/api/v1/audit/verify", headers=_auth(allowed)).status_code == 200
    for denied in (analyst_a, reviewer):
        assert client.get("/api/v1/audit/logs", headers=_auth(denied)).status_code == 403
        assert client.get("/api/v1/audit/verify", headers=_auth(denied)).status_code == 403

    # 3. Learning samples & review endpoints (Admin & Reviewer allowed; Analyst & Auditor denied)
    for allowed in (admin, reviewer):
        assert client.get("/api/v1/learning-samples", headers=_auth(allowed)).status_code == 200
    for denied in (analyst_a, auditor):
        assert client.get("/api/v1/learning-samples", headers=_auth(denied)).status_code == 403
        assert (
            client.patch(
                f"/api/v1/learning-samples/{sample.id}/review",
                headers=_auth(denied),
                json={"label": "VERIFIED"},
            ).status_code
            == 403
        )

    assert (
        client.patch(
            f"/api/v1/learning-samples/{sample.id}/review",
            headers=_auth(reviewer),
            json={"label": "VERIFIED", "notes": "Checked by reviewer."},
        ).status_code
        == 200
    )

    # 4. Human case review (Admin & Reviewer allowed; Analyst & Auditor denied)
    for denied in (analyst_a, auditor):
        assert (
            client.post(
                f"/api/v1/screenings/{case_a.request_id}/review",
                headers=_auth(denied),
                json={"decision": "Approved", "reason": "Unauthorized attempt."},
            ).status_code
            == 403
        )

    assert (
        client.post(
            f"/api/v1/screenings/{case_a.request_id}/review",
            headers=_auth(reviewer),
            json={"decision": "Approved", "reason": "Reviewer confirmed."},
        ).status_code
        == 200
    )

    # 5. Document screening upload (Reviewer & Auditor denied at RBAC layer before file parsing)
    dummy_file = ("doc.jpg", b"\xff\xd8\xff\xe0dummy", "image/jpeg")
    for denied in (reviewer, auditor):
        resp = client.post(
            "/api/v1/verify/document",
            headers=_auth(denied),
            files={"document": dummy_file},
        )
        assert resp.status_code == 403

    # 6. Case ownership for Analyst vs full read for Admin/Reviewer/Auditor
    assert (
        client.get(
            f"/api/v1/screenings/{case_a.request_id}", headers=_auth(analyst_a)
        ).status_code
        == 200
    )
    assert (
        client.get(
            f"/api/v1/screenings/{case_b.request_id}", headers=_auth(analyst_a)
        ).status_code
        == 403
    )
    for full_reader in (admin, reviewer, auditor):
        assert (
            client.get(
                f"/api/v1/screenings/{case_b.request_id}", headers=_auth(full_reader)
            ).status_code
            == 200
        )


def test_frontend_and_backend_rbac_matrix_consistency():
    html_path = Path(__file__).resolve().parents[1] / "frontend" / "index.html"
    html = html_path.read_text(encoding="utf-8")
    match = re.search(
        r"const\s+ROLE_PERMISSIONS\s*=\s*(\{[\s\S]*?\n\});", html
    )
    assert match is not None, "ROLE_PERMISSIONS block not found in frontend/index.html"

    js_obj = match.group(1)
    # Convert JS object literal keys/booleans to valid JSON for strict parsing
    json_str = re.sub(r"'([^']+)'", r'"\1"', js_obj)
    json_str = re.sub(r"(\b[a-zA-Z_][a-zA-Z0-9_]*\b)\s*:", r'"\1":', json_str)
    json_str = re.sub(r",\s*([}\]])", r"\1", json_str)
    fe_perms = json.loads(json_str)

    for role_enum in (Role.ADMINISTRATOR, Role.ANALYST, Role.REVIEWER, Role.AUDITOR):
        be = ROLE_PERMISSIONS[role_enum]
        fe = fe_perms[role_enum.value]
        assert fe["create"] is be["screen"], f"create/screen mismatch for {role_enum.value}"
        assert fe["review"] is be["review"], f"review mismatch for {role_enum.value}"
        assert fe["viewAudit"] is be["audit"], f"viewAudit/audit mismatch for {role_enum.value}"
        assert fe["manageUsers"] is be["admin"], f"manageUsers/admin mismatch for {role_enum.value}"
        assert fe["manageSettings"] is be["admin"], f"manageSettings/admin mismatch for {role_enum.value}"
