import io

import cv2
import numpy as np
from PIL import Image, PngImagePlugin
from pypdf import PdfWriter

from backend.app.services import forensics_service as fs


def _make_clean_synthetic_image(path, fmt="PNG", size=(320, 220)):
    img = np.full((size[1], size[0], 3), 240, dtype=np.uint8)
    # Add distinct non-repeating synthetic geometric features so image has good contrast/sharpness
    cv2.rectangle(img, (20, 20), (100, 120), (40, 80, 160), 2)
    cv2.circle(img, (220, 90), 35, (30, 140, 60), 2)
    cv2.line(img, (20, 170), (290, 170), (20, 20, 20), 2)
    cv2.putText(img, "SYNTHETIC ID", (115, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (10, 10, 10), 2)
    cv2.putText(img, "SAMPLE 2026", (115, 140), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (10, 10, 10), 1)
    Image.fromarray(img[:, :, ::-1]).save(path, format=fmt)


def _make_valid_pdf(path, pages=1):
    w = PdfWriter()
    for _ in range(pages):
        w.add_blank_page(width=300, height=200)
    with open(path, "wb") as f:
        w.write(f)


def test_clean_synthetic_image(tmp_path):
    p = tmp_path / "clean.png"
    _make_clean_synthetic_image(p, fmt="PNG")

    res = fs.analyze_document_forensics(source_path=str(p))
    assert res["overall_status"] == fs.STATUS_LOW_CONCERN
    assert res["forensic_score"] is not None and res["forensic_score"] < 0.25
    assert res["coverage"]["quality_sufficient"] is True
    assert "ela" in res["coverage"]["signals_not_applicable"]
    assert "image_quality" in res["coverage"]["signals_executed"]
    assert "image_metadata" in res["coverage"]["signals_executed"]
    assert "copy_move" in res["coverage"]["signals_executed"]


def test_synthetic_duplicated_region_image(tmp_path):
    p = tmp_path / "copymove.png"
    img = np.full((240, 360, 3), 235, dtype=np.uint8)
    # Create a textured 48x48 patch and clone it to two well-separated locations
    patch = np.zeros((48, 48, 3), dtype=np.uint8)
    cv2.circle(patch, (24, 24), 16, (20, 40, 180), 3)
    cv2.line(patch, (4, 4), (44, 44), (10, 120, 30), 2)
    img[24:72, 24:72] = patch
    img[144:192, 240:288] = patch
    img[24:72, 240:288] = patch
    Image.fromarray(img[:, :, ::-1]).save(p, format="PNG")

    res = fs.analyze_document_forensics(source_path=str(p))
    codes = {s["code"] for s in res["signals"]}
    assert "COPY_MOVE_DUPLICATED_REGIONS" in codes
    assert res["overall_status"] in {fs.STATUS_REVIEW_REQUIRED, fs.STATUS_HIGH_RISK}


def test_synthetic_image_with_editor_metadata(tmp_path):
    p = tmp_path / "edited.png"
    _make_clean_synthetic_image(p, fmt="PNG")
    # Re-save with PNG Software metadata tag
    with Image.open(p) as im:
        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", "Adobe Photoshop 2025")
        im.save(p, pnginfo=meta)

    res = fs.analyze_document_forensics(source_path=str(p))
    codes = {s["code"] for s in res["signals"]}
    assert "IMAGE_EDITOR_METADATA_DETECTED" in codes
    # Single metadata indicator alone must NOT escalate to HIGH_RISK_INDICATOR
    assert res["overall_status"] == fs.STATUS_REVIEW_REQUIRED


def test_poor_quality_blurred_image_returns_unable_to_verify(tmp_path):
    p = tmp_path / "blurry.png"
    img = np.full((200, 300, 3), 180, dtype=np.uint8)
    cv2.putText(img, "BLUR", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (160, 160, 160), 2)
    blurred = cv2.GaussianBlur(img, (31, 31), 15)
    Image.fromarray(blurred[:, :, ::-1]).save(p, format="PNG")

    res = fs.analyze_document_forensics(source_path=str(p))
    assert res["overall_status"] == fs.STATUS_UNABLE
    assert res["forensic_score"] is None
    assert res["coverage"]["quality_sufficient"] is False
    assert any(s["code"] == "INSUFFICIENT_IMAGE_QUALITY" for s in res["signals"])


def test_valid_synthetic_pdf_and_suspicious_pdf_indicators(tmp_path):
    clean_pdf = tmp_path / "clean.pdf"
    _make_valid_pdf(clean_pdf, pages=1)
    res_clean = fs.analyze_document_forensics(source_path=str(clean_pdf))
    assert res_clean["overall_status"] == fs.STATUS_LOW_CONCERN
    assert "pdf_structure" in res_clean["coverage"]["signals_executed"]

    # Suspicious PDF: incremental %%EOF + editor Producer + /JavaScript
    sus_pdf = tmp_path / "suspicious.pdf"
    w = PdfWriter()
    w.add_blank_page(width=300, height=200)
    w.add_metadata({"/Producer": "Adobe Acrobat Pro", "/CreationDate": "D:20250101", "/ModDate": "D:20250201"})
    w.add_js("app.alert('test');")
    buf = io.BytesIO()
    w.write(buf)
    base_bytes = buf.getvalue()
    # Append a valid incremental-style trailer preserving the original startxref offset
    import re as _re
    m = _re.search(rb"startxref\s+(\d+)", base_bytes)
    xref_off = m.group(1) if m else b"0"
    raw = base_bytes + b"\n% incremental update\nstartxref\n" + xref_off + b"\n%%EOF\n"
    sus_pdf.write_bytes(raw)

    res_sus = fs.analyze_document_forensics(source_path=str(sus_pdf))
    codes = {s["code"] for s in res_sus["signals"]}
    assert "PDF_INCREMENTAL_REVISIONS" in codes
    assert "PDF_ACTIVE_SCRIPT_OBJECTS" in codes
    assert "PDF_EDITOR_METADATA_DETECTED" in codes
    assert "PDF_TIMESTAMP_MODIFIED" in codes


def test_malformed_and_unsupported_files(tmp_path):
    bad_png = tmp_path / "corrupt.png"
    bad_png.write_bytes(b"not a real png")
    res_bad = fs.analyze_document_forensics(source_path=str(bad_png))
    assert res_bad["overall_status"] == fs.STATUS_UNABLE
    assert res_bad["forensic_score"] is None
    assert "image_decode" in res_bad["coverage"]["signals_errored"]

    unsupported = tmp_path / "notes.txt"
    unsupported.write_text("hello", encoding="utf-8")
    res_unsup = fs.analyze_document_forensics(source_path=str(unsupported))
    assert res_unsup["overall_status"] == fs.STATUS_UNABLE
    assert "unsupported_format" in res_unsup["coverage"]["signals_errored"]


def test_missing_ocr_coordinates_and_layout_outlier_privacy(tmp_path):
    p = tmp_path / "clean.jpg"
    _make_clean_synthetic_image(p, fmt="JPEG")

    # Missing OCR coordinates -> ocr_layout NOT_APPLICABLE, ELA executed
    res_no_ocr = fs.analyze_document_forensics(source_path=str(p), ocr_lines=["plain line"])
    assert "ocr_layout" in res_no_ocr["coverage"]["signals_not_applicable"]
    assert "ela" in res_no_ocr["coverage"]["signals_executed"]

    # OCR lines with height outlier & PII text -> PII must NOT appear in forensic output
    ocr_lines = [
        {"text": "SECRET AADHAAR 987654321098", "confidence": 0.9, "box": [10, 10, 100, 30]},
        {"text": "SYNTHETIC NAME", "confidence": 0.9, "box": [10, 40, 100, 60]},
        {"text": "SYNTHETIC DOB", "confidence": 0.9, "box": [10, 70, 100, 90]},
        {"text": "OUTLIER BOX", "confidence": 0.9, "box": [10, 100, 120, 195]},
    ]
    res_layout = fs.analyze_document_forensics(source_path=str(p), ocr_lines=ocr_lines)
    assert any(s["code"] == "OCR_LAYOUT_HEIGHT_OUTLIER" for s in res_layout["signals"])
    serialized = str(res_layout)
    assert "987654321098" not in serialized
    assert "SECRET AADHAAR" not in serialized


def test_individual_analyzer_failure_isolated(tmp_path, monkeypatch):
    p = tmp_path / "clean.png"
    _make_clean_synthetic_image(p, fmt="PNG")

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated copy-move crash")

    monkeypatch.setattr(fs, "analyze_copy_move", _boom)

    res = fs.analyze_document_forensics(source_path=str(p))
    assert "copy_move" in res["coverage"]["signals_errored"]
    assert "image_quality" in res["coverage"]["signals_executed"]
    assert "image_metadata" in res["coverage"]["signals_executed"]
    assert res["overall_status"] in {fs.STATUS_LOW_CONCERN, fs.STATUS_REVIEW_REQUIRED}


def test_ela_flat_background_jpeg_does_not_false_positive(tmp_path):
    p = tmp_path / "flat_card.jpg"
    _make_clean_synthetic_image(p, fmt="JPEG")
    res = fs.analyze_document_forensics(source_path=str(p))
    assert "ela" in res["coverage"]["signals_executed"]
    assert not any(s["code"] == "LOCALIZED_COMPRESSION_ANOMALY" for s in res["signals"])


def test_multi_signal_pdf_reaches_high_risk_and_oversized_file_rejected(tmp_path, monkeypatch):
    sus_pdf = tmp_path / "multi_sus.pdf"
    w = PdfWriter()
    w.add_blank_page(width=300, height=200)
    w.add_metadata({"/Producer": "Adobe Acrobat Pro"})
    w.add_js("app.alert('x');")
    buf = io.BytesIO()
    w.write(buf)
    base_bytes = buf.getvalue()
    import re as _re
    m = _re.search(rb"startxref\s+(\d+)", base_bytes)
    xref_off = m.group(1) if m else b"0"
    sus_pdf.write_bytes(base_bytes + b"\nstartxref\n" + xref_off + b"\n%%EOF\n")

    res = fs.analyze_document_forensics(source_path=str(sus_pdf))
    assert res["overall_status"] == fs.STATUS_HIGH_RISK

    # Oversized file guard returns UNABLE_TO_VERIFY without reading into memory
    monkeypatch.setattr(fs, "_MAX_FORENSIC_FILE_BYTES", 100)
    res_big = fs.analyze_document_forensics(source_path=str(sus_pdf))
    assert res_big["overall_status"] == fs.STATUS_UNABLE
    assert "pdf_structure" in res_big["coverage"]["signals_errored"]
