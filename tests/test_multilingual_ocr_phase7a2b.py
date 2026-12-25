import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import create_access_token, hash_password
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import User
from backend.app.services import ocr_service, paddle_ocr_service


def test_unicode_digit_normalization_bengali_and_hindi():
    assert ocr_service.normalize_unicode_digits("৯৮৭৬ ৫৪৩২ ১০৯৮") == "9876 5432 1098"
    assert ocr_service.normalize_unicode_digits("९८७६-५४३२-१०९८") == "9876-5432-1098"
    assert ocr_service.normalize_unicode_digits("DOB: ১২/০৫/১৯৯৮") == "DOB: 12/05/1998"
    assert ocr_service.normalize_unicode_digits("DOB: २५-०८-१९९५") == "DOB: 25-08-1995"


def test_date_normalization_unambiguous_vs_ambiguous():
    # Unambiguous formats -> ISO YYYY-MM-DD
    assert ocr_service.normalize_date("1999-05-12") == "1999-05-12"
    assert ocr_service.normalize_date("24/05/1998") == "1998-05-24"
    assert ocr_service.normalize_date("05/24/1998") == "1998-05-24"
    assert ocr_service.normalize_date("12 May 1999") == "1999-05-12"
    assert ocr_service.normalize_date("05/05/1999") == "1999-05-05"
    assert ocr_service.normalize_date("২৫/১২/১৯৯৪") == "1994-12-25"
    assert ocr_service.normalize_date("१५-०८-१९९०") == "1990-08-15"

    # Ambiguous dates -> must NOT guess
    assert ocr_service.normalize_date("05/06/1998") is None
    assert ocr_service.normalize_date("12/05/99") is None


def test_multilingual_field_extraction_preserves_raw_text():
    hindi_text = (
        "नाम: राहुल शर्मा\n"
        "जन्म तिथि: २५/०८/१९९५\n"
        "पुरुष\n"
        "९८७६ ५४३२ १०९८\n"
        "पता: नई दिल्ली, भारत"
    )
    hi_fields = ocr_service.extract_fields_from_text(hindi_text)
    assert hi_fields["name"] == "राहुल शर्मा"
    assert hi_fields["gender"] == "Male"
    assert hi_fields["date_of_birth"] == "1995-08-25"
    assert hi_fields["date_of_birth_raw"] == "25/08/1995"
    assert hi_fields["date_of_birth_normalized"] == "1995-08-25"
    assert hi_fields["document_number"] == "987654321098"
    assert hi_fields["address"] == "नई दिल्ली, भारत"

    bengali_text = (
        "নাম: অনির্বাণ সেন\n"
        "০৫/০৬/১৯৯৮\n"
        "মহিলা\n"
        "৯৮৭৬-৫৪৩২-১০৯৮\n"
        "ঠিকানা: কলকাতা, ভারত"
    )
    bn_fields = ocr_service.extract_fields_from_text(bengali_text)
    assert bn_fields["name"] == "অনির্বাণ সেন"
    assert bn_fields["gender"] == "Female"
    # Ambiguous 05/06/1998 is preserved raw and normalized is None
    assert bn_fields["date_of_birth"] == "05/06/1998"
    assert bn_fields["date_of_birth_raw"] == "05/06/1998"
    assert bn_fields["date_of_birth_normalized"] is None
    assert bn_fields["document_number"] == "987654321098"
    assert bn_fields["address"] == "কলকাতা, ভারত"


def test_unsupported_language_and_bengali_paddle_fallback(monkeypatch, tmp_path):
    img_path = tmp_path / "doc.png"
    img_path.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")

    # Unsupported language in PaddleOCR returns structured failure
    bn_paddle = paddle_ocr_service.run_paddle_ocr(str(img_path), lang="bn")
    assert bn_paddle["success"] is False
    assert "not supported" in bn_paddle["error"].lower()

    # Unsupported language in ocr_image falls back to 'en' safely
    seen_langs: list[str] = []

    def _mock_paddle(path, lang="en"):
        seen_langs.append(lang)
        return {
            "success": True,
            "text": "Name: Synthetic Fallback\nDOB: 24/05/1998",
            "lines": [{"text": "Name: Synthetic Fallback", "confidence": 0.9, "box": None}],
            "average_confidence": 0.9,
            "detected_text_regions": 1,
            "language_used": lang,
            "error": None,
        }

    monkeypatch.setattr(ocr_service, "run_paddle_ocr", _mock_paddle)
    monkeypatch.delenv("ENABLE_EXTERNAL_SARVAM_OCR", raising=False)

    res = ocr_service.hybrid_ocr(
        np.zeros((16, 16, 3), dtype=np.uint8),
        source_path=str(img_path),
        language="fr",
    )
    assert seen_langs == ["en"]
    assert res["language_used"] == "en"
    assert res["language_fallback"] is True
    assert res["external_ocr_used"] is False
    assert res["fields"]["date_of_birth"] == "1998-05-24"


def test_rbac_enforcement_for_document_screening_endpoint(tmp_path, monkeypatch):
    import io
    from PIL import Image
    import backend.app.api.routes as routes_mod

    db_path = tmp_path / "test_phase7a2b_rbac.db"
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
    monkeypatch.setattr(
        routes_mod.preprocess,
        "preprocess_document",
        lambda path: {"image": np.zeros((32, 32, 3), dtype=np.uint8), "debug": {}},
    )
    monkeypatch.setattr(
        routes_mod.ocr_service,
        "hybrid_ocr",
        lambda img, source_path=None: {
            "avg_confidence": 0.9,
            "fields": {"name": "Synthetic Applicant"},
            "text": "Synthetic Applicant",
            "engine": "mock",
        },
    )
    monkeypatch.setattr(
        routes_mod.anomaly_service,
        "analyze_document",
        lambda *args, **kwargs: {"anomaly_score": 0.1, "anomalies": []},
    )
    monkeypatch.setattr(
        routes_mod.risk_engine,
        "score",
        lambda *args, **kwargs: {
            "risk_score": 15,
            "classification": "LOW_RISK",
            "explanations": {"reasons": []},
        },
    )
    monkeypatch.setattr(
        routes_mod.authorized_source_service,
        "verify_document",
        lambda *args, **kwargs: {"performed": False},
    )

    db = TestingSessionLocal()
    admin = User(
        username="adm_7a2b",
        email="adm_7a2b@shieldx.io",
        name="Admin 7A2B",
        role="Administrator",
        password_hash=hash_password("Pass1234"),
        is_active=True,
    )
    analyst_a = User(
        username="ana_a_7a2b",
        email="ana_a_7a2b@shieldx.io",
        name="Analyst A 7A2B",
        role="Analyst",
        password_hash=hash_password("Pass1234"),
        is_active=True,
    )
    analyst_b = User(
        username="ana_b_7a2b",
        email="ana_b_7a2b@shieldx.io",
        name="Analyst B 7A2B",
        role="Analyst",
        password_hash=hash_password("Pass1234"),
        is_active=True,
    )
    reviewer = User(
        username="rev_7a2b",
        email="rev_7a2b@shieldx.io",
        name="Reviewer 7A2B",
        role="Reviewer",
        password_hash=hash_password("Pass1234"),
        is_active=True,
    )
    auditor = User(
        username="aud_7a2b",
        email="aud_7a2b@shieldx.io",
        name="Auditor 7A2B",
        role="Auditor",
        password_hash=hash_password("Pass1234"),
        is_active=True,
    )
    db.add_all([admin, analyst_a, analyst_b, reviewer, auditor])
    db.commit()
    for u in (admin, analyst_a, analyst_b, reviewer, auditor):
        db.refresh(u)
    db.close()

    buf = io.BytesIO()
    Image.new("RGB", (64, 64), color=(220, 220, 220)).save(buf, format="PNG")
    png_bytes = buf.getvalue()

    def _hdr(u: User) -> dict[str, str]:
        tok = create_access_token(
            user_id=u.id,
            username=u.username,
            role=u.role,
            token_version=u.token_version or 1,
        )
        return {"Authorization": f"Bearer {tok}"}

    client = TestClient(app)

    # Reviewer and Auditor are denied (403)
    for denied in (reviewer, auditor):
        resp = client.post(
            "/api/v1/verify/document",
            headers=_hdr(denied),
            files={"document": ("doc.png", png_bytes, "image/png")},
        )
        assert resp.status_code == 403

    # Administrator is permitted (200)
    admin_resp = client.post(
        "/api/v1/verify/document",
        headers=_hdr(admin),
        files={"document": ("admin_doc.png", png_bytes, "image/png")},
    )
    assert admin_resp.status_code == 200

    # Analyst is permitted (200), subject to ownership isolation
    ana_resp = client.post(
        "/api/v1/verify/document",
        headers=_hdr(analyst_a),
        files={"document": ("ana_doc.png", png_bytes, "image/png")},
    )
    assert ana_resp.status_code == 200
    ana_req_id = ana_resp.json()["request_id"]

    assert (
        client.get(f"/api/v1/screenings/{ana_req_id}", headers=_hdr(analyst_a)).status_code
        == 200
    )
    assert (
        client.get(f"/api/v1/screenings/{ana_req_id}", headers=_hdr(analyst_b)).status_code
        == 403
    )

    app.dependency_overrides.clear()
    engine.dispose()
