import io
import sys
import types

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
from backend.app.models import User
from backend.app.services import preprocess
from backend.app.utils import file_utils


def _make_pdf_bytes(num_pages: int, *, encrypt_password: str | None = None) -> bytes:
    writer = PdfWriter()
    for _ in range(num_pages):
        writer.add_blank_page(width=200, height=200)
    if encrypt_password:
        writer.encrypt(encrypt_password)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


@pytest.fixture()
def pdf_env(tmp_path, monkeypatch):
    db_path = tmp_path / "test_phase7a1.db"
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
        username="analyst_7a1",
        email="analyst_7a1@shieldx.io",
        name="Analyst 7A1",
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


def _install_mock_pdf2image(monkeypatch):
    fake_mod = types.ModuleType("pdf2image")
    fake_mod.convert_from_path = lambda path, first_page=1, last_page=1, dpi=180: [
        Image.new("RGB", (120, 80), color=(240, 240, 240))
    ]
    monkeypatch.setitem(sys.modules, "pdf2image", fake_mod)


def _mock_ocr_and_scoring(monkeypatch, routes_mod):
    monkeypatch.setattr(
        routes_mod.preprocess,
        "preprocess_document",
        lambda path: {"image": np.zeros((32, 32, 3), dtype=np.uint8), "debug": {}},
    )
    monkeypatch.setattr(
        routes_mod.ocr_service,
        "hybrid_ocr",
        lambda img, source_path=None: {
            "avg_confidence": 0.88,
            "fields": {"name": "PDF Applicant"},
            "raw_text": "PDF Applicant",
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
            "risk_score": 12,
            "classification": "LOW_RISK",
            "explanations": {"reasons": []},
        },
    )
    monkeypatch.setattr(
        routes_mod.authorized_source_service,
        "verify_document",
        lambda *args, **kwargs: {"performed": False},
    )


def test_pdf_to_image_converts_pdf_with_mocked_pdf2image(tmp_path, monkeypatch):
    _install_mock_pdf2image(monkeypatch)
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(_make_pdf_bytes(1))

    out_path = preprocess.pdf_to_image(str(pdf_path))
    assert out_path.endswith(".page1.png")
    with Image.open(out_path) as rendered:
        assert rendered.size == (120, 80)


def test_valid_single_and_multipage_front_back_pdf_upload(pdf_env, monkeypatch):
    _install_mock_pdf2image(monkeypatch)
    _mock_ocr_and_scoring(monkeypatch, pdf_env["routes_mod"])

    front_pdf = _make_pdf_bytes(1)
    back_pdf = _make_pdf_bytes(min(3, file_utils.MAX_PDF_PAGES))

    resp = pdf_env["client"].post(
        "/api/v1/verify/document",
        headers=pdf_env["headers"],
        files={
            "document": ("front.pdf", front_pdf, "application/pdf"),
            "document_back": ("back.pdf", back_pdf, "application/pdf"),
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "completed"
    assert body["document_back"]["provided"] is True
    assert list(pdf_env["upload_root"].iterdir()) == []


def test_pdf_exceeding_page_limit_rejected(pdf_env):
    too_many = _make_pdf_bytes(file_utils.MAX_PDF_PAGES + 1)
    resp = pdf_env["client"].post(
        "/api/v1/verify/document",
        headers=pdf_env["headers"],
        files={"document": ("many.pdf", too_many, "application/pdf")},
    )
    assert resp.status_code == 400
    assert "page count" in resp.json()["detail"].lower()
    assert list(pdf_env["upload_root"].iterdir()) == []


def test_encrypted_malformed_and_empty_pdfs_rejected_safely(pdf_env):
    client = pdf_env["client"]
    headers = pdf_env["headers"]
    upload_root = pdf_env["upload_root"]

    # Encrypted PDF
    encrypted_pdf = _make_pdf_bytes(1, encrypt_password="secret")
    resp_enc = client.post(
        "/api/v1/verify/document",
        headers=headers,
        files={"document": ("encrypted.pdf", encrypted_pdf, "application/pdf")},
    )
    assert resp_enc.status_code == 400
    assert "encrypted" in resp_enc.json()["detail"].lower()
    assert list(upload_root.iterdir()) == []

    # Empty 0-page PDF
    empty_pages_pdf = _make_pdf_bytes(0)
    resp_zero = client.post(
        "/api/v1/verify/document",
        headers=headers,
        files={"document": ("zero.pdf", empty_pages_pdf, "application/pdf")},
    )
    assert resp_zero.status_code == 400
    assert list(upload_root.iterdir()) == []

    # Empty 0-byte file
    resp_empty = client.post(
        "/api/v1/verify/document",
        headers=headers,
        files={"document": ("empty.pdf", b"", "application/pdf")},
    )
    assert resp_empty.status_code == 400
    assert list(upload_root.iterdir()) == []

    # Malformed PDF
    resp_bad = client.post(
        "/api/v1/verify/document",
        headers=headers,
        files={"document": ("bad.pdf", b"%PDF-1.4\ncorrupt", "application/pdf")},
    )
    assert resp_bad.status_code == 400
    assert list(upload_root.iterdir()) == []


def test_temp_cleanup_when_pdf_rendering_fails(pdf_env, monkeypatch):
    def _fail_render(*args, **kwargs):
        raise ValueError("Unable to render PDF document. Ensure the file is a valid, unencrypted PDF.")

    monkeypatch.setattr(pdf_env["routes_mod"].preprocess, "pdf_to_images", _fail_render)

    resp = pdf_env["client"].post(
        "/api/v1/verify/document",
        headers=pdf_env["headers"],
        files={"document": ("valid.pdf", _make_pdf_bytes(1), "application/pdf")},
    )
    assert resp.status_code == 400
    assert "unable to render pdf" in resp.json()["detail"].lower()
    assert list(pdf_env["upload_root"].iterdir()) == []


def test_multipage_pdf_processes_all_pages_in_order_without_overwriting_fields(
    pdf_env, monkeypatch
):
    _install_mock_pdf2image(monkeypatch)
    routes_mod = pdf_env["routes_mod"]

    monkeypatch.setattr(
        routes_mod.preprocess,
        "preprocess_document",
        lambda path: {"image": np.zeros((32, 32, 3), dtype=np.uint8), "debug": {}},
    )

    seen_sources: list[str] = []

    def _per_page_ocr(img, source_path=None):
        seen_sources.append(str(source_path))
        if str(source_path).endswith(".page1.png"):
            return {
                "avg_confidence": 0.90,
                "fields": {"name": "Alice Front", "date_of_birth": "1990-01-01"},
                "text": "PAGE 1 TEXT",
                "engine": "mock",
            }
        if str(source_path).endswith(".page2.png"):
            return {
                "avg_confidence": 0.80,
                "fields": {"name": "Alice Secondary", "address": "123 Main St"},
                "text": "PAGE 2 TEXT",
                "engine": "mock",
            }
        return {
            "avg_confidence": 0.70,
            "fields": {"document_number": "999988887777"},
            "text": "PAGE 3 TEXT",
            "engine": "mock",
        }

    monkeypatch.setattr(routes_mod.ocr_service, "hybrid_ocr", _per_page_ocr)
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

    front_pdf = _make_pdf_bytes(3)
    back_pdf = _make_pdf_bytes(2)

    resp = pdf_env["client"].post(
        "/api/v1/verify/document",
        headers=pdf_env["headers"],
        files={
            "document": ("front.pdf", front_pdf, "application/pdf"),
            "document_back": ("back.pdf", back_pdf, "application/pdf"),
        },
    )
    assert resp.status_code == 200
    body = resp.json()

    # Front processed 3 pages in order, Back processed 2 pages in order
    assert len(seen_sources) == 5
    assert seen_sources[0].endswith(".page1.png")
    assert seen_sources[1].endswith(".page2.png")
    assert seen_sources[2].endswith(".page3.png")
    assert seen_sources[3].endswith(".page1.png")
    assert seen_sources[4].endswith(".page2.png")

    doc = body["document"]
    assert doc["raw_text"] == "PAGE 1 TEXT\n\nPAGE 2 TEXT\n\nPAGE 3 TEXT"
    assert doc["ocr_confidence"] == pytest.approx(0.80, abs=1e-6)
    # Page 1 value preserved; conflicting page 2 value recorded in additional_extracted_fields
    assert doc["extracted_fields"]["name"] == "Alice Front"
    assert doc["extracted_fields"]["address"] == "123 Main St"
    assert doc["extracted_fields"]["document_number"] == "999988887777"
    assert doc["extracted_fields"]["additional_extracted_fields"]["name"] == [
        "Alice Front",
        "Alice Secondary",
    ]
    # Front/back separation preserved
    assert body["document_back"]["provided"] is True
    assert body["document_back"]["raw_text"] == "PAGE 1 TEXT\n\nPAGE 2 TEXT"
    # All uploaded PDFs and generated .pageN.png files cleaned up
    assert list(pdf_env["upload_root"].iterdir()) == []


def test_multipage_mid_render_failure_cleans_up_generated_pages(pdf_env, monkeypatch):
    call_count = {"n": 0}
    fake_mod = types.ModuleType("pdf2image")

    def _fail_on_page_2(path, first_page=1, last_page=1, dpi=180):
        call_count["n"] += 1
        if first_page == 2:
            raise RuntimeError("simulated page 2 render error")
        return [Image.new("RGB", (120, 80), color=(240, 240, 240))]

    fake_mod.convert_from_path = _fail_on_page_2
    monkeypatch.setitem(sys.modules, "pdf2image", fake_mod)

    resp = pdf_env["client"].post(
        "/api/v1/verify/document",
        headers=pdf_env["headers"],
        files={"document": ("three.pdf", _make_pdf_bytes(3), "application/pdf")},
    )
    assert resp.status_code == 400
    assert call_count["n"] == 2
    assert list(pdf_env["upload_root"].iterdir()) == []
