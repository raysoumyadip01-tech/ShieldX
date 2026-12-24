import os
import secrets
from pathlib import Path
from fastapi import UploadFile

DOCUMENT_EXT = {"jpg", "jpeg", "png", "pdf"}
SELFIE_EXT = {"jpg", "jpeg", "png"}
DOCUMENT_MIMES = {"image/jpeg", "image/png", "application/pdf"}
SELFIE_MIMES = {"image/jpeg", "image/png"}
MAX_FILE_SIZE = 10 * 1024 * 1024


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

    return detected


async def save_upload_file_tmp(upload_file: UploadFile, tmp_dir: str):
    path = os.path.join(tmp_dir, secure_filename(upload_file.filename or "upload"))
    total = 0
    try:
        with open(path, "wb") as buffer:
            while chunk := await upload_file.read(1024 * 1024):
                total += len(chunk)
                if total > MAX_FILE_SIZE:
                    raise ValueError("File exceeds the 10 MB size limit.")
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
