import json

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.audit_service import create_audit_event, sanitize_audit_details
from backend.app.audit_verify import verify_audit_chain
from backend.app.database import Base


@pytest.fixture()
def privacy_db(tmp_path):
    db_path = tmp_path / "test_phase6b4.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    TestingSessionLocal = sessionmaker(
        bind=engine, autocommit=False, autoflush=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=engine)
    yield TestingSessionLocal
    engine.dispose()


def test_passwords_hashes_jwts_and_auth_headers_redacted():
    raw = (
        "password=MySecret123;password_hash=$argon2id$v=19$hash;"
        "Authorization=Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxIn0.sigval1234;"
        "cookie=session_abc;x-api-key=sk_live_999;risk_score=42"
    )
    cleaned = sanitize_audit_details(raw)
    assert cleaned is not None
    assert "MySecret123" not in cleaned
    assert "$argon2id$" not in cleaned
    assert "eyJhbGciOi" not in cleaned
    assert "sigval1234" not in cleaned
    assert "session_abc" not in cleaned
    assert "sk_live_999" not in cleaned
    assert "risk_score=42" in cleaned
    assert "[REDACTED]" in cleaned


def test_nested_dicts_lists_and_json_strings_redacted():
    nested_payload = {
        "case_summary": {"risk_score": 18, "classification": "LOW_RISK"},
        "credentials": {
            "passwordHash": "argon_hash_value",
            "accessToken": "tok_xyz_123",
            "X-Api-Key": "secret_key_val",
        },
        "identity": [
            {"aadhaarNumber": "123456789012", "document_type": "Aadhaar"},
            {"passportNumber": "P9988776", "ocrText": "FULL OCR CONTENT HERE"},
        ],
        "filename": "john_doe_passport.pdf",
    }

    # Dict input
    cleaned_dict = json.loads(sanitize_audit_details(nested_payload))
    assert cleaned_dict["case_summary"] == {"risk_score": 18, "classification": "LOW_RISK"}
    assert cleaned_dict["credentials"]["passwordHash"] == "[REDACTED]"
    assert cleaned_dict["credentials"]["accessToken"] == "[REDACTED]"
    assert cleaned_dict["credentials"]["X-Api-Key"] == "[REDACTED]"
    assert cleaned_dict["identity"][0]["aadhaarNumber"] == "[REDACTED]"
    assert cleaned_dict["identity"][0]["document_type"] == "Aadhaar"
    assert cleaned_dict["identity"][1]["passportNumber"] == "[REDACTED]"
    assert cleaned_dict["identity"][1]["ocrText"] == "[REDACTED]"
    assert cleaned_dict["filename"] == "[REDACTED]"

    # JSON string input
    cleaned_json = json.loads(sanitize_audit_details(json.dumps(nested_payload)))
    assert cleaned_json == cleaned_dict


def test_sanitization_occurs_before_hash_and_chain_verifies(privacy_db):
    SessionLocal = privacy_db
    db = SessionLocal()

    ev = create_audit_event(
        db,
        action="DOCUMENT_SCREENING",
        result="REVIEW_REQUIRED",
        request_id="req-priv-1",
        actor_id="7",
        actor_role="Analyst",
        details={
            "risk_score": 55,
            "pan_number": "ABCDE1234F",
            "raw_text": "SENSITIVE DOCUMENT BODY",
        },
    )
    db.commit()

    assert "ABCDE1234F" not in ev.details
    assert "SENSITIVE DOCUMENT BODY" not in ev.details
    assert '"risk_score": 55' in ev.details
    assert verify_audit_chain(db=db) is True
    db.close()
