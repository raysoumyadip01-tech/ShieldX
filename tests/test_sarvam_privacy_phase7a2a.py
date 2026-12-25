import importlib
from pathlib import Path

import numpy as np

from backend.app.services import ocr_service, sarvam_service


def test_sarvam_import_and_startup_work_without_api_key(monkeypatch):
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    monkeypatch.delenv("ENABLE_EXTERNAL_SARVAM_OCR", raising=False)

    reloaded = importlib.reload(sarvam_service)
    assert reloaded.is_external_sarvam_enabled() is False
    assert reloaded.is_sarvam_configured() is False
    assert reloaded.get_sarvam_client() is None


def test_placeholder_and_empty_sarvam_keys_treated_as_unconfigured(monkeypatch, tmp_path):
    sample_file = tmp_path / "synthetic.png"
    sample_file.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")

    monkeypatch.setenv("ENABLE_EXTERNAL_SARVAM_OCR", "true")
    for key_val in ("", "   ", "YOUR_SARVAM_API_KEY"):
        monkeypatch.setenv("SARVAM_API_KEY", key_val)
        assert sarvam_service.is_sarvam_configured() is False
        assert sarvam_service.get_sarvam_client() is None
        res = sarvam_service.run_sarvam_digitise(str(sample_file))
        assert res["success"] is False
        assert "not configured" in res["error"].lower()


def test_hybrid_ocr_disabled_by_default_uses_local_only_and_never_calls_sarvam(
    monkeypatch, tmp_path
):
    monkeypatch.delenv("ENABLE_EXTERNAL_SARVAM_OCR", raising=False)
    monkeypatch.setenv("SARVAM_API_KEY", "synthetic-key-12345")

    sample_file = tmp_path / "synthetic.png"
    sample_file.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")

    monkeypatch.setattr(
        ocr_service,
        "ocr_image",
        lambda img, source_path=None: {
            "text": "Synthetic Local Text",
            "fields": {"name": "Synthetic User"},
            "avg_confidence": 0.91,
            "error": None,
            "engine": "paddleocr",
            "lines": ["Synthetic Local Text"],
        },
    )

    def _forbid_sarvam(*args, **kwargs):
        raise AssertionError("Sarvam must never be called when ENABLE_EXTERNAL_SARVAM_OCR is disabled")

    monkeypatch.setattr(ocr_service, "run_sarvam_digitise", _forbid_sarvam)

    res = ocr_service.hybrid_ocr(np.zeros((16, 16, 3), dtype=np.uint8), source_path=str(sample_file))
    assert res["text"] == "Synthetic Local Text"
    assert res["fields"] == {"name": "Synthetic User"}
    assert res["avg_confidence"] == 0.91
    assert res["error"] is None
    assert res["engine"] == "paddleocr"
    assert res["lines"] == ["Synthetic Local Text"]
    assert res["external_ocr_used"] is False


def test_hybrid_ocr_explicit_opt_in_missing_key_falls_back_to_local(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ENABLE_EXTERNAL_SARVAM_OCR", "true")
    monkeypatch.setenv("SARVAM_API_KEY", "")

    sample_file = tmp_path / "synthetic.png"
    sample_file.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")

    monkeypatch.setattr(
        ocr_service,
        "ocr_image",
        lambda img, source_path=None: {
            "text": "Local Fallback Text",
            "fields": {"name": "Fallback User"},
            "avg_confidence": 0.85,
            "error": None,
            "engine": "tesseract",
            "lines": ["Local Fallback Text"],
        },
    )

    res = ocr_service.hybrid_ocr(np.zeros((16, 16, 3), dtype=np.uint8), source_path=str(sample_file))
    assert res["engine"] == "hybrid_local_fallback"
    assert res["external_ocr_used"] is False
    assert res["text"] == "Local Fallback Text"
    assert res["fields"] == {"name": "Fallback User"}
    assert "not configured" in (res["sarvam_error"] or "").lower()


def test_hybrid_ocr_explicit_opt_in_with_key_uses_sarvam_and_sets_metadata(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("ENABLE_EXTERNAL_SARVAM_OCR", "true")
    monkeypatch.setenv("SARVAM_API_KEY", "synthetic-live-key")

    sample_file = tmp_path / "synthetic.png"
    sample_file.write_bytes(b"\x89PNG\r\n\x1a\nsynthetic")

    monkeypatch.setattr(
        ocr_service,
        "ocr_image",
        lambda img, source_path=None: {
            "text": "Local Text",
            "fields": {"name": "Local Name"},
            "avg_confidence": 0.88,
            "error": None,
            "engine": "paddleocr",
            "lines": ["Local Text"],
        },
    )
    monkeypatch.setattr(
        ocr_service,
        "run_sarvam_digitise",
        lambda path: {
            "success": True,
            "text": "Name: Synthetic Cloud Name\nDOB: 01/01/1995",
            "blocks": [{"block_id": "b1", "text": "Synthetic Cloud Name"}],
            "pages": [],
            "job_id": "job-synthetic-1",
            "error": None,
        },
    )

    res = ocr_service.hybrid_ocr(np.zeros((16, 16, 3), dtype=np.uint8), source_path=str(sample_file))
    assert res["engine"] == "hybrid"
    assert res["external_ocr_used"] is True
    assert res["sarvam_job_id"] == "job-synthetic-1"
    assert res["local_engine"] == "paddleocr"
    assert res["avg_confidence"] == 0.88
    assert res["fields"]["date_of_birth"] == "1995-01-01"
    assert res["fields"]["date_of_birth_raw"] == "01/01/1995"


def test_configuration_files_have_privacy_defaults_and_pypdf():
    root = Path(__file__).resolve().parents[1]
    reqs = (root / "backend" / "requirements.txt").read_text(encoding="utf-8")
    env_ex = (root / ".env.example").read_text(encoding="utf-8")
    compose = (root / "docker-compose.yml").read_text(encoding="utf-8")

    assert "pypdf==7.4.2" in reqs
    assert "ENABLE_EXTERNAL_SARVAM_OCR=false" in env_ex
    assert "ENABLE_EXTERNAL_SARVAM_OCR: ${ENABLE_EXTERNAL_SARVAM_OCR:-false}" in compose
