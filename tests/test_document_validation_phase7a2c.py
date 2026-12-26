import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import create_access_token, hash_password
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import Screening, User
from backend.app.services import document_validation_service as dvs
from backend.app.services import risk_engine


def _make_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(210, 215, 220)).save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf(pages: int) -> bytes:
    w = PdfWriter()
    for _ in range(pages):
        w.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    w.write(buf)
    return buf.getvalue()


def test_all_five_document_type_validators_and_masking():
    # 1. Aadhaar (valid format, disclaimer present, number masked)
    aadhaar_ok = dvs.validate_document(
        document_type="Aadhaar",
        extracted_fields={
            "name": "Synthetic User",
            "date_of_birth": "1995-05-12",
            "document_number": "987654321098",
            "gender": "Male",
        },
        ocr_confidence=0.92,
    )
    assert aadhaar_ok["format_valid"] is True
    assert aadhaar_ok["format_check_only"] is True
    assert "do not verify" in aadhaar_ok["disclaimer"].lower()
    assert aadhaar_ok["masked_identifiers"]["ocr_document_number"] == "********1098"
    assert "987654321098" not in str(aadhaar_ok)

    # Aadhaar invalid (starts with 0)
    aadhaar_bad = dvs.validate_document(
        document_type="Aadhaar Card",
        extracted_fields={"document_number": "012345678901"},
        ocr_confidence=0.9,
    )
    assert aadhaar_bad["format_valid"] is False
    assert any(f["code"] == "INVALID_DOCUMENT_NUMBER_FORMAT" for f in aadhaar_bad["findings"])

    # 2. PAN valid & invalid
    pan_ok = dvs.validate_document(
        document_type="PAN",
        extracted_fields={
            "name": "Synthetic Pan",
            "date_of_birth": "1990-01-15",
            "document_number": "ABCPE1234F",
        },
        ocr_confidence=0.9,
    )
    assert pan_ok["format_valid"] is True
    assert pan_ok["masked_identifiers"]["ocr_document_number"] == "******234F"
    assert "ABCPE1234F" not in str(pan_ok)

    pan_bad = dvs.validate_document(
        document_type="PAN Card",
        extracted_fields={"document_number": "ABCXE0000F"},
        ocr_confidence=0.9,
    )
    assert pan_bad["format_valid"] is False

    # 3. Passport valid & invalid
    pass_ok = dvs.validate_document(
        document_type="Passport",
        extracted_fields={
            "name": "Synthetic Traveler",
            "date_of_birth": "1988-03-20",
            "document_number": "K1234567",
        },
        ocr_confidence=0.9,
    )
    assert pass_ok["format_valid"] is True
    assert pass_ok["masked_identifiers"]["ocr_document_number"] == "****4567"
    assert "K1234567" not in str(pass_ok)

    pass_bad = dvs.validate_document(
        document_type="Passport",
        extracted_fields={"document_number": "A0000000"},
        ocr_confidence=0.9,
    )
    assert pass_bad["format_valid"] is False

    # 4. Voter ID valid & invalid
    voter_ok = dvs.validate_document(
        document_type="Voter ID",
        extracted_fields={"name": "Synthetic Voter", "document_number": "ABC1234567"},
        ocr_confidence=0.9,
    )
    assert voter_ok["format_valid"] is True
    assert voter_ok["masked_identifiers"]["ocr_document_number"] == "******4567"
    assert "ABC1234567" not in str(voter_ok)

    voter_bad = dvs.validate_document(
        document_type="Voter ID",
        extracted_fields={"document_number": "BAD"},
        ocr_confidence=0.9,
    )
    assert voter_bad["format_valid"] is False

    # 5. Driving Licence valid & impossible issue/expiry dates
    dl_ok = dvs.validate_document(
        document_type="Driving Licence",
        extracted_fields={
            "name": "Synthetic Driver",
            "date_of_birth": "1992-07-10",
            "document_number": "DL0120190012345",
        },
        ocr_confidence=0.9,
        dates_metadata={"dl_issue_date": "2020-01-01", "dl_valid_till": "2040-01-01"},
    )
    assert dl_ok["format_valid"] is True
    assert dl_ok["masked_identifiers"]["ocr_document_number"].endswith("2345")
    assert "DL0120190012345" not in str(dl_ok)

    dl_bad_dates = dvs.validate_document(
        document_type="Driver's License",
        extracted_fields={"document_number": "DL0120190012345"},
        ocr_confidence=0.9,
        dates_metadata={"dl_issue_date": "2025-05-01", "dl_valid_till": "2020-01-01"},
    )
    assert any(
        f["code"] == "IMPOSSIBLE_ISSUE_EXPIRY_COMBINATION" and f["category"] == "HIGH_RISK_INDICATOR"
        for f in dl_bad_dates["findings"]
    )


def test_missing_fields_ambiguous_dates_and_ocr_uncertainty_do_not_inflate_risk():
    res = dvs.validate_document(
        document_type="Aadhaar",
        extracted_fields={
            "date_of_birth": "05/06/1998",
            "date_of_birth_raw": "05/06/1998",
            "date_of_birth_normalized": None,
        },
        ocr_confidence=None,
    )
    codes = {f["code"] for f in res["findings"]}
    assert "OCR_CONFIDENCE_UNAVAILABLE" in codes
    assert "DOCUMENT_NUMBER_MISSING" in codes
    assert "MISSING_EXPECTED_FIELDS" in codes
    assert "AMBIGUOUS_DATE_OF_BIRTH" in codes
    assert not any(f["category"] == "HIGH_RISK_INDICATOR" for f in res["findings"])

    # Risk score must remain low/moderate (no fraud inflation from missing fields)
    scored = risk_engine.score(
        ocr_confidence=None,
        anomaly_score=0.0,
        face_similarity=None,
        cross_document=None,
        validation_result=res,
    )
    assert scored["risk_score"] <= 30
    assert scored["classification"] == "LOW_RISK"


def test_front_back_mismatch_and_multipage_conflict_affect_risk_bounded():
    res = dvs.validate_document(
        document_type="Aadhaar",
        extracted_fields={
            "name": "Alice Front",
            "date_of_birth": "1995-05-12",
            "document_number": "987654321098",
            "gender": "Female",
            "additional_extracted_fields": {"name": ["Alice Front", "Alice Page2"]},
        },
        back_provided=True,
        back_extracted_fields={
            "name": "Bob Different",
            "address": "123 Synthetic St",
        },
        ocr_confidence=0.9,
        pages_processed=2,
    )
    codes = {f["code"] for f in res["findings"]}
    assert "FRONT_BACK_FIELD_MISMATCH" in codes
    assert "MULTIPAGE_FIELD_CONFLICT" in codes
    assert res["front_back_comparison"]["mismatches"] == ["Name"]
    assert res["front_back_comparison"]["unavailable"] == ["Date of birth", "Document number", "Address"]

    scored = risk_engine.score(
        ocr_confidence=0.9,
        anomaly_score=0.1,
        face_similarity=None,
        cross_document=None,
        validation_result=res,
    )
    assert scored["risk_score"] > 15
    assert scored["explanations"]["validation_status"] == "HIGH_RISK_INDICATOR"


def test_end_to_end_validation_rbac_masking_and_sarvam_privacy(tmp_path, monkeypatch):
    import sys
    import types
    import backend.app.api.routes as routes_mod

    db_path = tmp_path / "test_phase7a2c.db"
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
    upload_root = tmp_path / "uploads"
    upload_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(routes_mod, "UPLOAD_ROOT", upload_root)
    monkeypatch.delenv("ENABLE_EXTERNAL_SARVAM_OCR", raising=False)

    fake_pdf2image = types.ModuleType("pdf2image")
    fake_pdf2image.convert_from_path = lambda path, first_page=1, last_page=1, dpi=180: [
        Image.new("RGB", (64, 64), color=(220, 220, 220))
    ]
    monkeypatch.setitem(sys.modules, "pdf2image", fake_pdf2image)
    monkeypatch.setattr(
        routes_mod.preprocess,
        "preprocess_document",
        lambda path: {"image": np.zeros((32, 32, 3), dtype=np.uint8), "debug": {}},
    )
    monkeypatch.setattr(
        routes_mod.ocr_service,
        "ocr_image",
        lambda img, source_path=None: {
            "text": "Name: Synthetic Citizen\nDOB: 24/05/1995\nMale\n9876 5432 1098",
            "fields": {
                "name": "Synthetic Citizen",
                "date_of_birth": "1995-05-24",
                "date_of_birth_raw": "24/05/1995",
                "date_of_birth_normalized": "1995-05-24",
                "gender": "Male",
                "document_number": "987654321098",
            },
            "avg_confidence": 0.91,
            "error": None,
            "engine": "paddleocr",
            "lines": [],
        },
    )
    monkeypatch.setattr(
        routes_mod.anomaly_service,
        "analyze_document",
        lambda *args, **kwargs: {"anomaly_score": 0.1, "indicators": []},
    )
    forensic_calls = []
    forensic_mode = {"value": "success"}
    forensic_payload = {
        "overall_status": "LOW_CONCERN", "forensic_score": 0.0,
        "confidence": 0.8, "coverage": {"signals_executed": ["pdf_structure"]},
        "signals": [{"source": "pdf_structure", "severity": "low", "explanation": "No suspicious structure signal."}],
        "limitations": ["Probabilistic signals only."],
    }
    def fake_forensics(**kwargs):
        forensic_calls.append(kwargs)
        if forensic_mode["value"] == "error":
            raise RuntimeError("synthetic forensic failure")
        if forensic_mode["value"] == "unavailable":
            return {"overall_status": "UNABLE_TO_VERIFY", "forensic_score": None, "confidence": 0.0, "coverage": {"signals_errored": ["file_load"]}, "signals": [], "limitations": []}
        return forensic_payload
    monkeypatch.setattr(routes_mod.forensics_service, "analyze_document_forensics", fake_forensics)
    monkeypatch.setattr(
        routes_mod.authorized_source_service,
        "verify_document",
        lambda *args, **kwargs: {"performed": False, "status": "NOT_CONFIGURED", "verified": False},
    )

    db = TestingSessionLocal()
    users = {
        "admin": User(username="adm_7a2c", email="adm@s.io", name="Adm", role="Administrator", password_hash=hash_password("Pass1234"), is_active=True),
        "analyst_a": User(username="ana_a_7a2c", email="aa@s.io", name="Ana A", role="Analyst", password_hash=hash_password("Pass1234"), is_active=True),
        "analyst_b": User(username="ana_b_7a2c", email="ab@s.io", name="Ana B", role="Analyst", password_hash=hash_password("Pass1234"), is_active=True),
        "reviewer": User(username="rev_7a2c", email="rev@s.io", name="Rev", role="Reviewer", password_hash=hash_password("Pass1234"), is_active=True),
        "auditor": User(username="aud_7a2c", email="aud@s.io", name="Aud", role="Auditor", password_hash=hash_password("Pass1234"), is_active=True),
    }
    db.add_all(list(users.values()))
    db.commit()
    for u in users.values():
        db.refresh(u)
    db.close()

    def _hdr(u: User):
        tok = create_access_token(u.id, u.username, u.role, u.token_version or 1)
        return {"Authorization": f"Bearer {tok}"}

    client = TestClient(app)

    # Reviewer & Auditor cannot screen
    for denied in (users["reviewer"], users["auditor"]):
        r = client.post(
            "/api/v1/verify/document",
            headers=_hdr(denied),
            files={"document": ("doc.png", _make_png(), "image/png")},
        )
        assert r.status_code == 403

    # Administrator can screen (200)
    adm_screen_resp = client.post(
        "/api/v1/verify/document",
        headers=_hdr(users["admin"]),
        data={"document_type": "PAN", "pan_number": "ABCPE1234F"},
        files={"document": ("admin_pan.png", _make_png(), "image/png")},
    )
    assert adm_screen_resp.status_code == 200
    assert adm_screen_resp.json()["validation"]["masked_identifiers"]["submitted_document_number"] == "******234F"

    # Analyst A screens a 2-page Aadhaar PDF
    resp = client.post(
        "/api/v1/verify/document",
        headers=_hdr(users["analyst_a"]),
        data={"document_type": "Aadhaar", "aadhaar_number": "987654321098"},
        files={"document": ("aadhaar.pdf", _make_pdf(2), "application/pdf")},
    )
    assert resp.status_code == 200
    body = resp.json()
    req_id = body["request_id"]
    assert body["validation"]["overall_status"] == "FORMAT_VALID"
    assert body["validation"]["masked_identifiers"]["ocr_document_number"] == "********1098"
    assert "987654321098" not in str(body["validation"])
    evidence = body["evidence"]
    assert len(forensic_calls) == 2  # Administrator and Analyst requests both executed the route.
    assert evidence["ocr"]["status"] == "SUCCESS"
    assert evidence["ocr"]["extracted_fields"]["document_number"] == "********1098"
    assert evidence["validation"]["status"] == "SUCCESS"
    assert evidence["anomaly"]["status"] == "NEGATIVE"
    assert evidence["forensics"]["status"] == "SUCCESS"
    assert evidence["face_comparison"]["status"] == "NOT_RUN"

    # Ownership: Analyst A & Reviewer & Auditor & Admin can read; Analyst B gets 403
    assert client.get(f"/api/v1/screenings/{req_id}", headers=_hdr(users["analyst_a"])).status_code == 200
    assert client.get(f"/api/v1/screenings/{req_id}", headers=_hdr(users["analyst_b"])).status_code == 403
    assert client.get(f"/api/v1/screenings/{req_id}", headers=_hdr(users["reviewer"])).status_code == 200
    assert client.get(f"/api/v1/screenings/{req_id}", headers=_hdr(users["auditor"])).status_code == 200
    assert client.get(f"/api/v1/screenings/{req_id}", headers=_hdr(users["admin"])).status_code == 200
    assert client.get(f"/api/v1/screenings/{req_id}", headers=_hdr(users["analyst_a"])).json()["evidence"] == evidence

    # Persisted verification_data masks aadhaar_number
    db = TestingSessionLocal()
    row = db.query(Screening).filter(Screening.request_id == req_id).first()
    assert row is not None
    assert row.verification_data["aadhaar_number"] == "********1098"
    assert row.verification_data["validation"]["overall_status"] == "FORMAT_VALID"
    assert row.verification_data["evidence"] == evidence
    db.close()

    # A performed SSIM comparison reports a measurement, never a biometric match.
    monkeypatch.setattr(routes_mod.face_service, "compare_faces", lambda *args, **kwargs: {"performed": True, "similarity": 0.88, "notes": None})
    face_resp = client.post(
        "/api/v1/verify/document", headers=_hdr(users["analyst_a"]),
        files={"document": ("face.png", _make_png(), "image/png"), "selfie": ("selfie.png", _make_png(), "image/png")},
    )
    assert face_resp.status_code == 200
    face_evidence = face_resp.json()["evidence"]["face_comparison"]
    assert face_evidence["status"] == "SUCCESS"
    assert face_evidence["similarity"] == 0.88
    assert face_evidence["outcome"] == "SIMILARITY_MEASURED"
    assert "no match threshold" in face_evidence["limitations"][0]

    # Forensic inability and exceptions stay distinct and never provide a score.
    for mode, expected in (("unavailable", "UNAVAILABLE"), ("error", "ERROR")):
        forensic_mode["value"] = mode
        failed_evidence_resp = client.post(
            "/api/v1/verify/document", headers=_hdr(users["admin"]),
            files={"document": (f"{mode}.png", _make_png(), "image/png")},
        )
        assert failed_evidence_resp.status_code == 200
        failed_evidence = failed_evidence_resp.json()["evidence"]["forensics"]
        assert failed_evidence["status"] == expected
        assert failed_evidence["forensic_score"] is None
        assert failed_evidence_resp.json()["risk_score"] < 100

    # Existing role rules: only Admin/Reviewer can decide; only Admin/Auditor read global audit.
    review_url = f"/api/v1/screenings/{req_id}/review"
    review_payload = {"decision": "Approved", "reason": "Synthetic evidence reviewed."}
    assert client.post(review_url, headers=_hdr(users["analyst_a"]), json=review_payload).status_code == 403
    assert client.post(review_url, headers=_hdr(users["auditor"]), json=review_payload).status_code == 403
    assert client.post("/api/v1/audit/logs", headers=_hdr(users["analyst_a"]), json={}).status_code == 405
    assert client.get("/api/v1/audit/logs", headers=_hdr(users["reviewer"])).status_code == 403

    # Audit logs must not contain raw Aadhaar number
    audit_resp = client.get("/api/v1/audit/logs", headers=_hdr(users["auditor"]))
    assert audit_resp.status_code == 200
    assert "987654321098" not in str(audit_resp.json())

    app.dependency_overrides.clear()
    engine.dispose()
