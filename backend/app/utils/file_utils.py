import os
import re
import secrets
from pathlib import Path
from fastapi import UploadFile
from PIL import Image, UnidentifiedImageError

DOCUMENT_EXT = {"jpg", "jpeg", "png", "pdf"}
SELFIE_EXT = {"jpg", "jpeg", "png"}
DOCUMENT_MIMES = {"image/jpeg", "image/png", "application/pdf"}
SELFIE_MIMES = {"image/jpeg", "image/png"}
MAX_FILE_SIZE = int(os.getenv("SHIELDX_MAX_UPLOAD_BYTES", str(10 * 1024 * 1024)))
MAX_IMAGE_WIDTH = int(os.getenv("SHIELDX_MAX_IMAGE_WIDTH", "8000"))
MAX_IMAGE_HEIGHT = int(os.getenv("SHIELDX_MAX_IMAGE_HEIGHT", "8000"))
MAX_IMAGE_PIXELS = int(os.getenv("SHIELDX_MAX_IMAGE_PIXELS", "25000000"))
MAX_PDF_PAGES = int(os.getenv("SHIELDX_MAX_PDF_PAGES", os.getenv("MAX_PDF_PAGES", "10")))
MAX_RENDERED_PAGE_WIDTH = int(os.getenv("SHIELDX_MAX_RENDERED_PAGE_WIDTH", "8000"))
MAX_RENDERED_PAGE_HEIGHT = int(os.getenv("SHIELDX_MAX_RENDERED_PAGE_HEIGHT", "8000"))
MAX_RENDERED_PAGE_PIXELS = int(os.getenv("SHIELDX_MAX_RENDERED_PAGE_PIXELS", "25000000"))
MAX_TOTAL_PROCESSING_PIXELS = int(os.getenv("SHIELDX_MAX_TOTAL_PROCESSING_PIXELS", "100000000"))

Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def allowed_file(filename: str, selfie=False):
    ext = Path(filename).suffix.lower().lstrip(".")
    return ext in (SELFIE_EXT if selfie else DOCUMENT_EXT)


def secure_filename(filename):
    return secrets.token_hex(16) + Path(filename).suffix.lower()


def detect_file_signature(header: bytes) -> str | None:
    """Identify supported file types from their binary magic-byte signatures."""
    if header.startswith(b"\xff\xd8\xff"):
        return "jpg"
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if header.lstrip().startswith(b"%PDF-"):
        return "pdf"
    return None


def validate_upload_content(
    file_path: str,
    filename: str,
    content_type: str | None = None,
    selfie: bool = False,
) -> str:
    """
    Validate actual file magic-byte signature, extension consistency, and MIME type.
    Returns the detected canonical type ('jpg', 'png', or 'pdf').
    """
    with open(file_path, "rb") as f:
        header = f.read(32)

    detected = detect_file_signature(header)
    allowed_sigs = {"jpg", "png"} if selfie else {"jpg", "png", "pdf"}
    if not detected or detected not in allowed_sigs:
        raise ValueError(
            "Invalid or unsupported file signature. File content does not match an allowed format."
        )

    ext = Path(filename or "").suffix.lower().lstrip(".")
    canonical_ext = "jpg" if ext == "jpeg" else ext
    if canonical_ext and canonical_ext != detected:
        raise ValueError(
            f"File extension '.{ext}' does not match actual file content ({detected.upper()})."
        )

    if content_type:
        mime = content_type.split(";")[0].strip().lower()
        allowed_mimes = SELFIE_MIMES if selfie else DOCUMENT_MIMES
        if mime != "application/octet-stream":
            if mime not in allowed_mimes:
                raise ValueError(f"Unsupported MIME type '{mime}'.")
            expected_mime = {
                "jpg": "image/jpeg",
                "png": "image/png",
                "pdf": "application/pdf",
            }[detected]
            if mime != expected_mime:
                raise ValueError(
                    f"Declared MIME type '{mime}' does not match actual file content ({detected.upper()})."
                )

    if detected in {"jpg", "png"}:
        _validate_image_dimensions(file_path)
    elif detected == "pdf":
        _validate_pdf_page_count(file_path)

    return detected


def _validate_image_dimensions(file_path: str) -> None:
    """Enforce pixel and dimension bounds without full decompression-bomb allocation."""
    try:
        with Image.open(file_path) as img:
            width, height = img.size
            if width <= 0 or height <= 0:
                raise ValueError("Invalid image dimensions.")
            if width > MAX_IMAGE_WIDTH or height > MAX_IMAGE_HEIGHT:
                raise ValueError(
                    f"Image dimensions ({width}x{height}) exceed maximum allowed ({MAX_IMAGE_WIDTH}x{MAX_IMAGE_HEIGHT})."
                )
            if width * height > MAX_IMAGE_PIXELS:
                raise ValueError(
                    f"Image pixel count exceeds maximum allowed ({MAX_IMAGE_PIXELS} pixels)."
                )
            img.verify()
    except Image.DecompressionBombError as exc:
        raise ValueError("Image exceeds maximum allowed pixel dimensions.") from exc
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("Invalid or corrupted image file.") from exc


def _validate_pdf_page_count(file_path: str) -> None:
    """Enforce maximum PDF page count without rendering pages."""
    try:
        from pypdf import PdfReader

        reader = PdfReader(file_path)
        if reader.is_encrypted:
            raise ValueError(
                "Encrypted or password-protected PDF files are not supported."
            )
        page_count = len(reader.pages)
        total_pixels = 0
        for page in reader.pages:
            width = int(float(page.mediabox.width) * 2.5 + 0.999)
            height = int(float(page.mediabox.height) * 2.5 + 0.999)
            pixels = width * height
            if width <= 0 or height <= 0:
                raise ValueError("PDF contains invalid page dimensions.")
            if width > MAX_RENDERED_PAGE_WIDTH or height > MAX_RENDERED_PAGE_HEIGHT or pixels > MAX_RENDERED_PAGE_PIXELS:
                raise ValueError("PDF page render dimensions exceed configured limits.")
            total_pixels += pixels
            if total_pixels > MAX_TOTAL_PROCESSING_PIXELS:
                raise ValueError("PDF total processing workload exceeds configured pixel limit.")
    except ImportError:
        with open(file_path, "rb") as f:
            raw = f.read()
        page_count = len(re.findall(rb"/Type\s*/Page\b", raw))
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Invalid or unreadable PDF file.") from exc

    if page_count <= 0:
        raise ValueError("PDF contains no readable pages.")
    if page_count > MAX_PDF_PAGES:
        raise ValueError(
            f"PDF page count ({page_count}) exceeds maximum allowed ({MAX_PDF_PAGES} pages)."
        )


async def save_upload_file_tmp(upload_file: UploadFile, tmp_dir: str):
    path = os.path.join(tmp_dir, secure_filename(upload_file.filename or "upload"))
    total = 0
    try:
        with open(path, "wb") as buffer:
            while chunk := await upload_file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_FILE_SIZE:
                    raise ValueError(f"File exceeds the {MAX_FILE_SIZE} byte size limit.")
                buffer.write(chunk)
    except Exception:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
        raise
    finally:
        await upload_file.close()
    return path
