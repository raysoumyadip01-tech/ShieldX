import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.security import create_access_token, hash_password
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import User
from backend.app.utils import file_utils


def _make_png_bytes(width: int = 64, height: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color=(200, 210, 220)).save(buf, format="PNG")
    return buf.getvalue()


def _make_pdf_bytes(num_pages: int) -> bytes:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture()
def upload_env(tmp_path, monkeypatch):
    db_path = tmp_path / "test_phase6b5.db"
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
    import backend.app.api.routes as routes_mod

    monkeypatch.setattr(routes_mod, "UPLOAD_ROOT", upload_root)

    db = TestingSessionLocal()
    analyst = User(
        username="analyst_6b5",
        email="analyst_6b5@shieldx.io",
        name="Analyst 6B5",
        role="Analyst",
        password_hash=hash_password("AnalystPass123"),
        is_active=True,
    )
    db.add(analyst)
    db.commit()
    db.refresh(analyst)
    db.close()

    token = create_access_token(
        user_id=analyst.id,
        username=analyst.username,
        role=analyst.role,
        token_version=analyst.token_version or 1,
    )
    client = TestClient(app)
    yield {
        "client": client,
        "headers": {"Authorization": f"Bearer {token}"},
        "upload_root": upload_root,
        "routes_mod": routes_mod,
    }

    app.dependency_overrides.clear()
    engine.dispose()


def _mock_pipeline(monkeypatch, routes_mod):
    import numpy as np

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
            "fields": {"name": "Test Applicant"},
            "raw_text": "Test Applicant",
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


def test_valid_image_and_front_back_upload_with_cleanup(upload_env, monkeypatch):
    _mock_pipeline(monkeypatch, upload_env["routes_mod"])
    client = upload_env["client"]
    headers = upload_env["headers"]
    upload_root = upload_env["upload_root"]

    png_bytes = _make_png_bytes(64, 64)
    resp = client.post(
        "/api/v1/verify/document",
        headers=headers,
        files={
            "document": ("front.png", png_bytes, "image/png"),
            "document_back": ("back.png", png_bytes, "image/png"),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["document_back"]["provided"] is True
    assert list(upload_root.iterdir()) == []


def test_oversized_image_dimensions_and_decompression_bomb_rejected(upload_env, tmp_path):
    # 1. Dimension limit (> MAX_IMAGE_WIDTH)
    oversized_path = tmp_path / "wide.png"
    Image.new("RGB", (file_utils.MAX_IMAGE_WIDTH + 1, 10)).save(oversized_path, format="PNG")
    with pytest.raises(ValueError, match="Image dimensions"):
        file_utils.validate_upload_content(str(oversized_path), "wide.png", "image/png")

    # 2. Decompression bomb / pixel limit
    bomb_bytes = _make_png_bytes(6000, 5000)  # 30,000,000 > 25,000,000 MAX_IMAGE_PIXELS
    resp = upload_env["client"].post(
        "/api/v1/verify/document",
        headers=upload_env["headers"],
        files={"document": ("bomb.png", bomb_bytes, "image/png")},
    )
    assert resp.status_code == 400
    assert "pixel" in resp.json()["detail"].lower()
    assert list(upload_env["upload_root"].iterdir()) == []


def test_pdf_exceeding_page_limit_and_malformed_pdf_rejected(upload_env):
    client = upload_env["client"]
    headers = upload_env["headers"]
    upload_root = upload_env["upload_root"]

    # Exceeds MAX_PDF_PAGES (10)
    too_many_pages = _make_pdf_bytes(file_utils.MAX_PDF_PAGES + 1)
    resp_pages = client.post(
        "/api/v1/verify/document",
        headers=headers,
        files={"document": ("many.pdf", too_many_pages, "application/pdf")},
    )
    assert resp_pages.status_code == 400
    assert "page count" in resp_pages.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []

    # Malformed PDF with valid %PDF- header
    malformed_pdf = b"%PDF-1.4\nthis is not a valid pdf structure"
    resp_bad = client.post(
        "/api/v1/verify/document",
        headers=headers,
        files={"document": ("bad.pdf", malformed_pdf, "application/pdf")},
    )
    assert resp_bad.status_code == 400
    assert "pdf" in resp_bad.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []


def test_unsupported_signature_and_oversized_upload_cleanup(upload_env, monkeypatch):
    client = upload_env["client"]
    headers = upload_env["headers"]
    upload_root = upload_env["upload_root"]

    # Unsupported magic bytes disguised as .png
    resp_sig = client.post(
        "/api/v1/verify/document",
        headers=headers,
        files={"document": ("fake.png", b"MZ\x90\x00not_an_image", "image/png")},
    )
    assert resp_sig.status_code == 400
    assert "signature" in resp_sig.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []

    # Oversized upload (> MAX_FILE_SIZE)
    monkeypatch.setattr(file_utils, "MAX_FILE_SIZE", 1024)
    big_png = _make_png_bytes(512, 512)
    assert len(big_png) > 1024
    resp_size = client.post(
        "/api/v1/verify/document",
        headers=headers,
        files={"document": ("big.png", big_png, "image/png")},
    )
    assert resp_size.status_code == 413
    assert "size limit" in resp_size.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []


def test_temp_cleanup_after_downstream_processing_failure(upload_env, monkeypatch):
    routes_mod = upload_env["routes_mod"]
    upload_root = upload_env["upload_root"]

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated C:/internal/secret/path failure")

    monkeypatch.setattr(routes_mod.preprocess, "preprocess_document", _boom)

    resp = upload_env["client"].post(
        "/api/v1/verify/document",
        headers=upload_env["headers"],
        files={"document": ("valid.png", _make_png_bytes(64, 64), "image/png")},
    )
    assert resp.status_code == 500
    # Internal exception path must not leak in 500 detail
    assert "C:/internal/secret/path" not in resp.json()["detail"]
    assert list(upload_root.iterdir()) == []
