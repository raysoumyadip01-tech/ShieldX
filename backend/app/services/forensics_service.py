"""
Standalone Document Forensics & Tampering Detection Engine for ShieldX.

Provides independent, explainable forensic signals on raw, unmodified uploaded
files (images and PDFs). Never claims definitive authenticity or forgery, and
never stores extracted PII or OCR text in forensic evidence.
"""

from __future__ import annotations

import io
import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ExifTags, Image, UnidentifiedImageError

STATUS_LOW_CONCERN = "LOW_CONCERN"
STATUS_REVIEW_REQUIRED = "REVIEW_REQUIRED"
STATUS_HIGH_RISK = "HIGH_RISK_INDICATOR"
STATUS_UNABLE = "UNABLE_TO_VERIFY"

_SUSPICIOUS_EDITORS = (
    "photoshop",
    "adobe",
    "gimp",
    "canva",
    "lightroom",
    "corel",
    "paint.net",
    "snapseed",
    "picsart",
    "illustrator",
    "affinity",
    "inkscape",
    "acrobat",
    "pdfium",
    "foxit",
    "sejda",
    "ilovepdf",
    "smallpdf",
)

_MIN_BLUR_VARIANCE = 35.0
_MIN_CONTRAST_STD = 12.0
_MAX_ANALYSIS_DIM = 1600
_MAX_IMAGE_PIXELS = 25_000_000
_MAX_FORENSIC_FILE_BYTES = 15 * 1024 * 1024
_MAX_PDF_INSPECT_PAGES = 10


def _make_signal(
    *,
    code: str,
    source: str,
    severity: str,
    confidence: float | None,
    message: str,
    evidence: dict[str, Any] | None = None,
    limitation: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "source": source,
        "severity": severity,
        "confidence": round(float(confidence), 3) if confidence is not None else None,
        "message": message,
        "evidence": evidence or {},
        "limitation": limitation,
    }


def _load_raw_image(source_path: str) -> tuple[np.ndarray | None, str | None]:
    """Load raw image bytes without denoising or CLAHE; return (BGR array, format)."""
    try:
        if os.path.getsize(source_path) > _MAX_FORENSIC_FILE_BYTES:
            return None, None
        with Image.open(source_path) as pil_img:
            w, h = pil_img.size
            if w <= 0 or h <= 0 or (w * h) > _MAX_IMAGE_PIXELS:
                return None, None
            fmt = (pil_img.format or Path(source_path).suffix.lstrip(".")).upper()
            rgb = pil_img.convert("RGB")
            arr = np.array(rgb)
            if arr.ndim != 3 or arr.shape[2] != 3:
                return None, fmt
            return arr[:, :, ::-1].copy(), fmt
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return None, None


def _resize_for_analysis(img: np.ndarray, max_dim: int = _MAX_ANALYSIS_DIM) -> np.ndarray:
    h, w = img.shape[:2]
    largest = max(h, w)
    if largest <= max_dim:
        return img
    scale = max_dim / float(largest)
    return cv2.resize(
        img,
        (max(1, int(w * scale)), max(1, int(h * scale))),
        interpolation=cv2.INTER_AREA,
    )


def analyze_image_quality(img_bgr: np.ndarray) -> dict[str, Any]:
    """Assess blur and contrast on the raw decoded image."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    contrast_std = float(gray.std())
    h, w = gray.shape[:2]

    quality_sufficient = (
        blur_var >= _MIN_BLUR_VARIANCE
        and contrast_std >= _MIN_CONTRAST_STD
        and min(h, w) >= 64
    )

    signals: list[dict[str, Any]] = []
    if not quality_sufficient:
        signals.append(
            _make_signal(
                code="INSUFFICIENT_IMAGE_QUALITY",
                source="image_quality",
                severity="low",
                confidence=0.8,
                message=(
                    f"Image quality is insufficient for reliable forensic analysis "
                    f"(blur_var={blur_var:.1f}, contrast_std={contrast_std:.1f})."
                ),
                evidence={
                    "blur_variance": round(blur_var, 2),
                    "contrast_std": round(contrast_std, 2),
                    "width": w,
                    "height": h,
                },
                limitation="Low-resolution, blurry, or low-contrast scans cannot be reliably evaluated for tampering.",
            )
        )

    return {
        "status": "EXECUTED",
        "quality_sufficient": quality_sufficient,
        "metrics": {
            "blur_variance": round(blur_var, 2),
            "contrast_std": round(contrast_std, 2),
        },
        "signals": signals,
    }


def analyze_image_metadata(source_path: str) -> dict[str, Any]:
    """Inspect EXIF and image info tags for editing-software or timestamp anomalies."""
    signals: list[dict[str, Any]] = []
    try:
        with Image.open(source_path) as img:
            info = dict(img.info or {})
            exif_raw = img.getexif()
            exif_map: dict[str, str] = {}
            if exif_raw:
                for tag_id, val in exif_raw.items():
                    tag_name = str(ExifTags.TAGS.get(tag_id, tag_id))
                    exif_map[tag_name] = str(val)[:200]
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError):
        return {
            "status": "ERROR",
            "signals": [],
            "reason": "Unable to read image metadata.",
        }

    if not info and not exif_map:
        return {
            "status": "EXECUTED",
            "signals": [],
            "metadata_present": False,
        }

    software_candidates = [
        exif_map.get("Software", ""),
        exif_map.get("ProcessingSoftware", ""),
        str(info.get("Software", "")),
        str(info.get("Creator", "")),
        str(info.get("XML:com.adobe.xmp", "")),
    ]
    combined_software = " ".join(s for s in software_candidates if s).strip()
    lowered = combined_software.lower()
    matched_editors = sorted({ed for ed in _SUSPICIOUS_EDITORS if ed in lowered})

    if matched_editors:
        signals.append(
            _make_signal(
                code="IMAGE_EDITOR_METADATA_DETECTED",
                source="image_metadata",
                severity="medium",
                confidence=0.75,
                message=(
                    "Image metadata references editing or processing software: "
                    + ", ".join(matched_editors)
                ),
                evidence={"matched_tools": matched_editors},
                limitation="Legitimate cropping, scanning, or PDF-to-image export tools can also write software tags.",
            )
        )

    dt_orig = exif_map.get("DateTimeOriginal", "").strip()
    dt_mod = exif_map.get("DateTime", "").strip()
    if dt_orig and dt_mod and dt_orig != dt_mod:
        signals.append(
            _make_signal(
                code="IMAGE_TIMESTAMP_MODIFIED",
                source="image_metadata",
                severity="low",
                confidence=0.55,
                message="Image modification timestamp differs from original capture timestamp.",
                evidence={"has_original_dt": True, "has_modified_dt": True},
                limitation="Re-saving, rotation, or messaging-app compression can alter EXIF timestamps.",
            )
        )

    return {
        "status": "EXECUTED",
        "signals": signals,
        "metadata_present": True,
    }


def analyze_image_ela(source_path: str, img_bgr: np.ndarray, img_fmt: str | None) -> dict[str, Any]:
    """
    Compute localized JPEG Error Level Analysis (ELA) variance.
    Only applicable to JPEG inputs; lossless PNGs return NOT_APPLICABLE.
    """
    if (img_fmt or "").upper() not in {"JPEG", "JPG"}:
        return {
            "status": "NOT_APPLICABLE",
            "signals": [],
            "reason": "ELA applies only to lossy JPEG images.",
        }

    work = _resize_for_analysis(img_bgr, max_dim=1200)
    rgb = work[:, :, ::-1]
    pil_orig = Image.fromarray(rgb)
    buf = io.BytesIO()
    pil_orig.save(buf, format="JPEG", quality=90)
    buf.seek(0)
    with Image.open(buf) as recompressed:
        recomp_arr = np.array(recompressed.convert("RGB"), dtype=np.float32)

    diff = np.abs(np.array(rgb, dtype=np.float32) - recomp_arr)
    gray_diff = diff.mean(axis=2)

    h, w = gray_diff.shape
    bh = max(16, h // 8)
    bw = max(16, w // 8)
    block_means: list[float] = []
    for y in range(0, h - bh + 1, bh):
        for x in range(0, w - bw + 1, bw):
            block_means.append(float(gray_diff[y : y + bh, x : x + bw].mean()))

    if len(block_means) < 4:
        return {"status": "SKIPPED", "signals": [], "reason": "Image too small for block ELA."}

    arr_means = np.array(block_means, dtype=np.float32)
    med = float(np.median(arr_means))
    mad = max(float(np.median(np.abs(arr_means - med))), 0.75)
    max_val = float(arr_means.max())
    max_z = float((max_val - med) / mad)
    overall_mean = float(gray_diff.mean())

    signals: list[dict[str, Any]] = []
    if max_z >= 5.5 and max_val > max(8.0, med * 2.5):
        signals.append(
            _make_signal(
                code="LOCALIZED_COMPRESSION_ANOMALY",
                source="ela",
                severity="medium",
                confidence=min(0.8, 0.4 + (max_z - 5.5) * 0.05),
                message=(
                    f"Localized JPEG compression residual outlier detected (max_z={max_z:.2f})."
                ),
                evidence={
                    "ela_mean": round(overall_mean, 3),
                    "block_max_z": round(max_z, 3),
                    "blocks_evaluated": len(block_means),
                },
                limitation="ELA is sensitive to WhatsApp/social recompression, high-contrast borders, and text; never proof of tampering alone.",
            )
        )

    return {
        "status": "EXECUTED",
        "signals": signals,
        "metrics": {"ela_mean": round(overall_mean, 3), "block_max_z": round(max_z, 3)},
    }


def analyze_copy_move(img_bgr: np.ndarray) -> dict[str, Any]:
    """
    Detect duplicated non-uniform patches separated spatially to avoid false matches
    on adjacent background textures.
    """
    work = _resize_for_analysis(img_bgr, max_dim=800)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    patch = 24
    stride = 24
    if h < patch * 2 or w < patch * 2:
        return {"status": "SKIPPED", "signals": [], "reason": "Image too small for copy-move check."}

    candidates: list[tuple[int, int, np.ndarray]] = []
    for y in range(0, h - patch + 1, stride):
        for x in range(0, w - patch + 1, stride):
            blk = gray[y : y + patch, x : x + patch].astype(np.float32)
            std = float(blk.std())
            if std < 12.0:
                continue  # skip uniform / low-texture regions
            gx = np.abs(np.diff(blk, axis=1)).mean()
            gy = np.abs(np.diff(blk, axis=0)).mean()
            if min(float(gx), float(gy)) < 3.0:
                continue  # skip 1D straight lines / card borders
            norm_blk = (blk - float(blk.mean())) / std
            candidates.append((x, y, norm_blk.flatten()))

    if len(candidates) > 140:
        indices = np.linspace(0, len(candidates) - 1, 140, dtype=int)
        candidates = [candidates[idx] for idx in indices]

    if len(candidates) < 2:
        return {"status": "EXECUTED", "signals": [], "duplicated_pairs": 0}

    min_spatial_dist = float(patch * 2.0)
    matched_pairs = 0
    dim = float(patch * patch)
    for i in range(len(candidates) - 1):
        x1, y1, v1 = candidates[i]
        for j in range(i + 1, len(candidates)):
            x2, y2, v2 = candidates[j]
            dist = float(np.hypot(x2 - x1, y2 - y1))
            if dist < min_spatial_dist:
                continue
            corr = float(np.dot(v1, v2) / dim)
            if corr >= 0.96:
                matched_pairs += 1

    signals: list[dict[str, Any]] = []
    if matched_pairs >= 2:
        signals.append(
            _make_signal(
                code="COPY_MOVE_DUPLICATED_REGIONS",
                source="copy_move",
                severity="high" if matched_pairs >= 4 else "medium",
                confidence=min(0.85, 0.5 + matched_pairs * 0.06),
                message=f"Detected {matched_pairs} spatially separated near-identical image patch pairs.",
                evidence={"duplicated_pairs": matched_pairs, "patches_inspected": len(candidates)},
                limitation="Repeated security watermarks, QR/grid patterns, or template logos can produce similar patch correlations.",
            )
        )

    return {
        "status": "EXECUTED",
        "signals": signals,
        "duplicated_pairs": matched_pairs,
    }


def analyze_ocr_layout(ocr_lines: list[Any] | None, img_shape: tuple[int, int] | None = None) -> dict[str, Any]:
    """
    Evaluate geometric consistency of OCR bounding boxes (height and alignment outliers).
    Never stores or exposes OCR text contents in forensic evidence.
    """
    if not ocr_lines:
        return {
            "status": "NOT_APPLICABLE",
            "signals": [],
            "reason": "No OCR line bounding boxes provided.",
        }

    heights: list[float] = []
    lefts: list[float] = []
    for item in ocr_lines:
        if not isinstance(item, dict):
            continue
        box = item.get("box")
        if not box:
            continue
        try:
            if isinstance(box[0], (list, tuple)):
                xs = [float(p[0]) for p in box]
                ys = [float(p[1]) for p in box]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
            elif len(box) == 4:
                x1, y1, x2, y2 = [float(v) for v in box]
            else:
                continue
            bh = abs(y2 - y1)
            if bh > 1.0:
                heights.append(bh)
                lefts.append(x1)
        except (TypeError, ValueError, IndexError):
            continue

    if len(heights) < 3:
        return {
            "status": "NOT_APPLICABLE",
            "signals": [],
            "reason": "Insufficient bounding-box geometry for layout outlier analysis.",
        }

    h_arr = np.array(heights, dtype=np.float32)
    med_h = float(np.median(h_arr))
    mad_h = float(np.median(np.abs(h_arr - med_h))) + 1e-6
    height_outliers = int(np.sum(np.abs(h_arr - med_h) / mad_h > 4.5))

    signals: list[dict[str, Any]] = []
    if height_outliers >= 1:
        signals.append(
            _make_signal(
                code="OCR_LAYOUT_HEIGHT_OUTLIER",
                source="ocr_layout",
                severity="medium",
                confidence=0.6,
                message=f"Detected {height_outliers} text-box height outlier(s) relative to document median line height.",
                evidence={
                    "boxes_evaluated": len(heights),
                    "median_height_px": round(med_h, 2),
                    "height_outliers": height_outliers,
                },
                limitation="Multi-size headers, seals, or wrapped lines on legitimate ID cards naturally vary in height.",
            )
        )

    return {
        "status": "EXECUTED",
        "signals": signals,
        "boxes_evaluated": len(heights),
    }


def analyze_pdf_structure(source_path: str, ocr_text: str | None = None) -> dict[str, Any]:
    """
    Inspect raw PDF structure, incremental revisions (%%EOF count), producer/creator
    metadata, annotations/JS, and embedded text vs OCR text availability.
    """
    try:
        if os.path.getsize(source_path) > _MAX_FORENSIC_FILE_BYTES:
            return {"status": "ERROR", "signals": [], "reason": "PDF exceeds forensic inspection size limit."}
        raw = Path(source_path).read_bytes()
    except OSError:
        return {"status": "ERROR", "signals": [], "reason": "Unable to read PDF bytes."}

    if not raw.lstrip().startswith(b"%PDF-"):
        return {"status": "ERROR", "signals": [], "reason": "Invalid PDF header."}

    eof_count = len(re.findall(rb"(?m)^%%EOF\r?$", raw))
    has_js = bool(re.search(rb"/(?:JavaScript|JS)\b", raw))

    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            return {
                "status": "ERROR",
                "signals": [
                    _make_signal(
                        code="ENCRYPTED_PDF_UNSUPPORTED",
                        source="pdf_structure",
                        severity="medium",
                        confidence=0.9,
                        message="PDF is encrypted; structural inspection cannot proceed.",
                        evidence={},
                        limitation="Encrypted PDFs cannot be inspected without decryption.",
                    )
                ],
            }
        meta = dict(reader.metadata or {})
        page_count = len(reader.pages)
        inspect_pages = reader.pages[:_MAX_PDF_INSPECT_PAGES]
        embedded_texts = [(p.extract_text() or "").strip() for p in inspect_pages]
        embedded_len = sum(len(t) for t in embedded_texts)
    except Exception:
        return {"status": "ERROR", "signals": [], "reason": "Malformed or unreadable PDF structure."}

    signals: list[dict[str, Any]] = []
    if eof_count > 1:
        signals.append(
            _make_signal(
                code="PDF_INCREMENTAL_REVISIONS",
                source="pdf_revisions",
                severity="medium",
                confidence=0.7,
                message=f"PDF contains {eof_count} revision markers (%%EOF), indicating post-creation edits or incremental saves.",
                evidence={"eof_count": eof_count, "page_count": page_count},
                limitation="Digital signatures or legitimate form saves can also append incremental PDF revisions.",
            )
        )

    if has_js:
        signals.append(
            _make_signal(
                code="PDF_ACTIVE_SCRIPT_OBJECTS",
                source="pdf_scripts",
                severity="high",
                confidence=0.85,
                message="PDF contains JavaScript/JS action objects unusual for static identity scans.",
                evidence={"has_js_objects": True, "page_count": page_count},
                limitation="Some interactive government PDF forms embed benign validation scripts.",
            )
        )

    producer = str(meta.get("/Producer", "") or "")
    creator = str(meta.get("/Creator", "") or "")
    combined_tools = f"{producer} {creator}".lower()
    matched_tools = sorted({ed for ed in _SUSPICIOUS_EDITORS if ed in combined_tools})
    if matched_tools:
        signals.append(
            _make_signal(
                code="PDF_EDITOR_METADATA_DETECTED",
                source="pdf_metadata",
                severity="medium",
                confidence=0.75,
                message="PDF metadata references editing/conversion tools: " + ", ".join(matched_tools),
                evidence={"matched_tools": matched_tools, "page_count": page_count},
                limitation="Standard PDF printers and document scanners often set Producer/Creator metadata.",
            )
        )

    create_dt = str(meta.get("/CreationDate", "") or "").strip()
    mod_dt = str(meta.get("/ModDate", "") or "").strip()
    if create_dt and mod_dt and create_dt != mod_dt:
        signals.append(
            _make_signal(
                code="PDF_TIMESTAMP_MODIFIED",
                source="pdf_metadata",
                severity="low",
                confidence=0.55,
                message="PDF ModDate differs from CreationDate.",
                evidence={"has_creation_date": True, "has_mod_date": True},
                limitation="Re-saving or annotating a PDF updates ModDate.",
            )
        )

    # Embedded text vs OCR text discrepancy (without storing text/PII)
    if ocr_text is not None:
        ocr_len = len(ocr_text.strip())
        if embedded_len == 0 and ocr_len > 40:
            signals.append(
                _make_signal(
                    code="PDF_IMAGE_ONLY_NO_TEXT_LAYER",
                    source="pdf_text_layer",
                    severity="low",
                    confidence=0.6,
                    message="PDF contains rasterized image content with no embedded text layer.",
                    evidence={"embedded_text_chars": embedded_len, "ocr_text_chars": ocr_len},
                    limitation="Scanned documents exported to PDF normally lack an embedded text layer.",
                )
            )
        elif embedded_len > 40 and ocr_len > 40:
            ratio = min(embedded_len, ocr_len) / float(max(embedded_len, ocr_len))
            if ratio < 0.35:
                signals.append(
                    _make_signal(
                        code="PDF_TEXT_VS_OCR_LENGTH_MISMATCH",
                        source="pdf_text_layer",
                        severity="medium",
                        confidence=0.65,
                        message="Significant length discrepancy between PDF embedded text layer and visible OCR text.",
                        evidence={
                            "embedded_text_chars": embedded_len,
                            "ocr_text_chars": ocr_len,
                            "length_ratio": round(ratio, 3),
                        },
                        limitation="Multi-column layouts or non-Latin fonts can cause embedded vs OCR character count differences.",
                    )
                )

    return {
        "status": "EXECUTED",
        "signals": signals,
        "page_count": page_count,
    }


def analyze_document_forensics(
    *,
    source_path: str,
    ocr_lines: list[Any] | None = None,
    ocr_text: str | None = None,
) -> dict[str, Any]:
    """
    Run independent forensic analyzers on the raw uploaded file.
    Isolates per-analyzer errors and separates score, confidence, and coverage.
    """
    limitations = [
        "Forensic indicators are probabilistic signals, not proof of forgery or authenticity.",
        "Messaging-app compression (e.g., WhatsApp), scanning, and resizing can trigger compression or metadata signals.",
    ]

    if not source_path or not os.path.exists(source_path):
        return {
            "forensic_score": None,
            "confidence": 0.0,
            "coverage": {
                "signals_executed": [],
                "signals_skipped": [],
                "signals_not_applicable": [],
                "signals_errored": ["file_load"],
                "quality_sufficient": False,
            },
            "overall_status": STATUS_UNABLE,
            "signals": [],
            "limitations": limitations,
        }

    ext = Path(source_path).suffix.lower()
    executed: list[str] = []
    skipped: list[str] = []
    not_applicable: list[str] = []
    errored: list[str] = []
    all_signals: list[dict[str, Any]] = []
    quality_sufficient = True

    def _record_outcome(name: str, res: dict[str, Any]):
        st = res.get("status", "ERROR")
        if st == "EXECUTED":
            executed.append(name)
        elif st == "SKIPPED":
            skipped.append(name)
        elif st == "NOT_APPLICABLE":
            not_applicable.append(name)
        else:
            errored.append(name)
        all_signals.extend(res.get("signals") or [])

    if ext == ".pdf":
        not_applicable.extend(["image_quality", "image_metadata", "ela", "copy_move"])
        try:
            pdf_res = analyze_pdf_structure(source_path, ocr_text=ocr_text)
        except Exception:
            pdf_res = {"status": "ERROR", "signals": []}
        _record_outcome("pdf_structure", pdf_res)

        try:
            layout_res = analyze_ocr_layout(ocr_lines)
        except Exception:
            layout_res = {"status": "ERROR", "signals": []}
        _record_outcome("ocr_layout", layout_res)

        if "pdf_structure" in errored:
            quality_sufficient = False
    elif ext in {".jpg", ".jpeg", ".png"}:
        not_applicable.append("pdf_structure")
        img_bgr, img_fmt = _load_raw_image(source_path)
        if img_bgr is None:
            return {
                "forensic_score": None,
                "confidence": 0.0,
                "coverage": {
                    "signals_executed": [],
                    "signals_skipped": ["image_metadata", "ela", "copy_move", "ocr_layout"],
                    "signals_not_applicable": ["pdf_structure"],
                    "signals_errored": ["image_decode"],
                    "quality_sufficient": False,
                },
                "overall_status": STATUS_UNABLE,
                "signals": [],
                "limitations": limitations,
            }

        try:
            q_res = analyze_image_quality(img_bgr)
        except Exception:
            q_res = {"status": "ERROR", "quality_sufficient": False, "signals": []}
        _record_outcome("image_quality", q_res)
        quality_sufficient = bool(q_res.get("quality_sufficient", False))

        for name, fn in (
            ("image_metadata", lambda: analyze_image_metadata(source_path)),
            ("ela", lambda: analyze_image_ela(source_path, img_bgr, img_fmt)),
            ("copy_move", lambda: analyze_copy_move(img_bgr)),
            ("ocr_layout", lambda: analyze_ocr_layout(ocr_lines, img_bgr.shape[:2])),
        ):
            try:
                res = fn()
            except Exception:
                res = {"status": "ERROR", "signals": []}
            _record_outcome(name, res)
    else:
        return {
            "forensic_score": None,
            "confidence": 0.0,
            "coverage": {
                "signals_executed": [],
                "signals_skipped": [],
                "signals_not_applicable": ["image_quality", "image_metadata", "ela", "copy_move", "ocr_layout", "pdf_structure"],
                "signals_errored": ["unsupported_format"],
                "quality_sufficient": False,
            },
            "overall_status": STATUS_UNABLE,
            "signals": [],
            "limitations": limitations,
        }

    # Aggregate status & score carefully:
    # 1. Poor-quality or zero executed signals -> UNABLE_TO_VERIFY (never inflate risk)
    if not executed or not quality_sufficient:
        return {
            "forensic_score": None,
            "confidence": 0.2 if executed else 0.0,
            "coverage": {
                "signals_executed": executed,
                "signals_skipped": skipped,
                "signals_not_applicable": not_applicable,
                "signals_errored": errored,
                "quality_sufficient": quality_sufficient,
            },
            "overall_status": STATUS_UNABLE,
            "signals": all_signals,
            "limitations": limitations,
        }

    weights = {"low": 0.1, "medium": 0.25, "high": 0.45}
    raw_score = sum(weights.get(s["severity"], 0.1) for s in all_signals)
    forensic_score = round(min(1.0, raw_score), 3)

    # Require multiple independent signal sources for HIGH_RISK_INDICATOR
    suspicious_sources = {
        s["source"] for s in all_signals if s["severity"] in {"medium", "high"}
    }
    if len(suspicious_sources) >= 2 and forensic_score >= 0.5:
        overall_status = STATUS_HIGH_RISK
    elif suspicious_sources or forensic_score >= 0.25:
        overall_status = STATUS_REVIEW_REQUIRED
    else:
        overall_status = STATUS_LOW_CONCERN

    coverage_ratio = len(executed) / max(1, len(executed) + len(errored))
    confidence = round(min(1.0, 0.35 + 0.55 * coverage_ratio), 3)

    return {
        "forensic_score": forensic_score,
        "confidence": confidence,
        "coverage": {
            "signals_executed": executed,
            "signals_skipped": skipped,
            "signals_not_applicable": not_applicable,
            "signals_errored": errored,
            "quality_sufficient": quality_sufficient,
        },
        "overall_status": overall_status,
        "signals": all_signals,
        "limitations": limitations,
    }
