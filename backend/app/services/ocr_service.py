import re
from datetime import date

import cv2
import numpy as np
from PIL import Image
from .paddle_ocr_service import run_paddle_ocr
from .sarvam_service import is_external_sarvam_enabled, run_sarvam_digitise

_BENGALI_TO_ASCII_DIGITS = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
_DEVANAGARI_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")

SUPPORTED_OCR_LANGUAGES = {"en", "hi", "bn"}
_TESSERACT_LANG_MAP = {
    "en": "eng",
    "hi": "hin",
    "bn": "ben",
}

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


def normalize_unicode_digits(text: str) -> str:
    """Convert Bengali and Devanagari (Hindi) numerals to ASCII digits."""
    if not text:
        return text
    return text.translate(_BENGALI_TO_ASCII_DIGITS).translate(_DEVANAGARI_TO_ASCII_DIGITS)


def normalize_date(value: str) -> str | None:
    """
    Normalize unambiguous date strings to ISO YYYY-MM-DD.
    Returns None for ambiguous dates (e.g. 05/06/1998 or 2-digit years) instead of guessing.
    """
    if not value:
        return None
    cleaned = normalize_unicode_digits(value).strip()

    # 1. YYYY-MM-DD / YYYY/MM/DD / YYYY.MM.DD (always unambiguous)
    m_ymd = re.fullmatch(r"(\d{4})[/\-\.](\d{1,2})[/\-\.](\d{1,2})", cleaned)
    if m_ymd:
        y, m, d = int(m_ymd.group(1)), int(m_ymd.group(2)), int(m_ymd.group(3))
        try:
            return date(y, m, d).isoformat()
        except ValueError:
            return None

    # 2. Named month formats: "12 May 1999", "12-May-1999", "May 12, 1999"
    m_dmy_text = re.fullmatch(
        r"(\d{1,2})[\s\-/\.]+([A-Za-z]+)[\s\-/,\.]+(\d{4})", cleaned
    )
    if m_dmy_text:
        d, mon_str, y = int(m_dmy_text.group(1)), m_dmy_text.group(2).lower(), int(m_dmy_text.group(3))
        m = _MONTH_MAP.get(mon_str)
        if m:
            try:
                return date(y, m, d).isoformat()
            except ValueError:
                return None

    m_mdy_text = re.fullmatch(
        r"([A-Za-z]+)[\s\-/\.]+(\d{1,2})[\s,]+(\d{4})", cleaned
    )
    if m_mdy_text:
        mon_str, d, y = m_mdy_text.group(1).lower(), int(m_mdy_text.group(2)), int(m_mdy_text.group(3))
        m = _MONTH_MAP.get(mon_str)
        if m:
            try:
                return date(y, m, d).isoformat()
            except ValueError:
                return None

    # 3. Numeric 4-digit-year DD/MM/YYYY or MM/DD/YYYY (only if unambiguous)
    m_num = re.fullmatch(r"(\d{1,2})[/\-\.](\d{1,2})[/\-\.](\d{4})", cleaned)
    if m_num:
        a, b, y = int(m_num.group(1)), int(m_num.group(2)), int(m_num.group(3))
        if a > 12 and 1 <= b <= 12:
            try:
                return date(y, b, a).isoformat()
            except ValueError:
                return None
        if b > 12 and 1 <= a <= 12:
            try:
                return date(y, a, b).isoformat()
            except ValueError:
                return None
        if a == b and 1 <= a <= 12:
            try:
                return date(y, a, b).isoformat()
            except ValueError:
                return None
        # Both <= 12 and a != b -> ambiguous; never guess
        return None

    return None

try:
    import pytesseract
    from pytesseract import Output

    TESSERACT_AVAILABLE = True
except Exception:
    TESSERACT_AVAILABLE = False


def image_to_pil(img_cv):
    """Convert an OpenCV BGR image to a PIL RGB image."""
    return Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB))


def normalize_spaces(text):
    """Normalize repeated whitespace."""
    return re.sub(r"\s+", " ", text).strip()


def normalize_aadhaar_number(text):
    """
    Convert common OCR variants of an Aadhaar-style number
    into a 12-digit string when possible.
    """
    digits = re.sub(r"\D", "", text)

    if len(digits) == 12:
        return digits

    return None


def extract_aadhaar_number(text):
    """
    Look for a 12-digit Aadhaar-style number (including Hindi/Bengali numerals).

    Handles:
        9876 5432 1098
        987654321098
        9876-5432-1098
    """
    normalized_text = normalize_unicode_digits(text)
    patterns = [
        r"\b(\d{4})\s+(\d{4})\s+(\d{4})\b",
        r"\b(\d{4})-(\d{4})-(\d{4})\b",
        r"\b(\d{12})\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, normalized_text)

        if match:
            if len(match.groups()) == 3:
                number = "".join(match.groups())
            else:
                number = match.group(1)

            normalized = normalize_aadhaar_number(number)

            if normalized:
                return normalized

    return None


def extract_document_number(text):
    """Extract Aadhaar, PAN, Voter ID, or Passport document numbers."""
    aadhaar = extract_aadhaar_number(text)
    if aadhaar:
        return aadhaar

    normalized_text = normalize_unicode_digits(text)
    for pattern in (
        r"\b([A-Z]{5}\d{4}[A-Z])\b",       # PAN
        r"\b([A-Z]{3}\d{7})\b",            # Voter ID
        r"\b([A-Z]\d{7})\b",               # Indian Passport
    ):
        match = re.search(pattern, normalized_text)
        if match:
            return match.group(1)

    return None


def extract_name(lines):
    """
    Extract a person's name from common ID-card layouts.

    Example:
        Cristiano Ronaldo
    """
    name_labels = [
        "name",
        "full name",
        "naam",
        "नाम",
        "নাম",
    ]

    for index, line in enumerate(lines):
        clean = line.strip()

        if not clean:
            continue

        lower = clean.lower()

        for label in name_labels:
            if lower.startswith(label):
                candidate = re.sub(
                    rf"^{re.escape(label)}\s*[:\-]?\s*",
                    "",
                    clean,
                    flags=re.IGNORECASE,
                ).strip()

                if is_reasonable_name(candidate):
                    return candidate

        # If the OCR line contains a known name label with text after it.
        if "name:" in lower:
            candidate = clean.split(":", 1)[1].strip()

            if is_reasonable_name(candidate):
                return candidate

    # Fallback:
    # Look for a line containing 2-4 alphabetic words.
    excluded_words = {
        "aadhaar",
        "aadhar",
        "male",
        "female",
        "india",
        "government",
        "address",
        "dob",
        "date",
        "birth",
        "year",
        "your",
    }

    for line in lines:
        candidate = line.strip()

        if not candidate:
            continue

        words = candidate.split()

        if 2 <= len(words) <= 4:
            if all(re.fullmatch(r"[A-Za-z.'-]+", word) for word in words):
                if not any(word.lower() in excluded_words for word in words):
                    return candidate

    return None


def is_reasonable_name(value):
    """Basic validation for a person-name candidate (Latin, Devanagari, or Bengali scripts)."""
    if not value:
        return False

    words = value.split()

    if not (1 <= len(words) <= 5):
        return False

    if len(value) < 2 or len(value) > 80:
        return False

    return all(
        re.fullmatch(r"[A-Za-z\u0900-\u097F\u0980-\u09FF.'-]+", word)
        for word in words
    )


def extract_gender(text):
    """Extract gender from English, Hindi, and Bengali ID-card wording."""
    lower = text.lower()

    if re.search(r"\bmale\b", lower) or "पुरुष" in text or "পুরুষ" in text:
        return "Male"

    if re.search(r"\bfemale\b", lower) or "महिला" in text or "स्त्री" in text or "মহিলা" in text or "নারী" in text:
        return "Female"

    if re.search(r"\btransgender\b", lower) or "ट्रांसजेंडर" in text or "তৃতীয় লিঙ্গ" in text:
        return "Transgender"

    return None


def extract_date_of_birth(text):
    """
    Extract common date formats (including Bengali/Hindi digits and month names).
    """
    normalized_text = normalize_unicode_digits(text)
    patterns = [
        r"\b\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2}\b",
        r"\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{4}\b",
        r"\b\d{1,2}[\s\-/\.]+(?:Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|Sept|September|Oct|October|Nov|November|Dec|December)[\s\-/,\.]+\d{4}\b",
        r"\b(?:Jan|January|Feb|February|Mar|March|Apr|April|May|Jun|June|Jul|July|Aug|August|Sep|Sept|September|Oct|October|Nov|November|Dec|December)[\s\-/\.]+\d{1,2}[\s,]+\d{4}\b",
        r"\b\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2}\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, normalized_text, flags=re.IGNORECASE)

        if match:
            return match.group(0)

    return None


def extract_address(lines):
    for index, line in enumerate(lines):
        clean = line.strip()

        if not clean:
            continue

        lower = clean.lower()

        if (
            lower.startswith("address")
            or clean.startswith("पता")
            or clean.startswith("ঠিকানা")
        ):
            candidate = re.sub(
                r"^(?:address|पता|ঠিকানা)\s*[:\-]?\s*",
                "",
                clean,
                flags=re.IGNORECASE,
            ).strip()

            if candidate:
                return candidate

            if index + 1 < len(lines):
                next_line = lines[index + 1].strip()

                if next_line:
                    return next_line

    location_patterns = [
        r"\b[A-Za-z]+,\s*[A-Za-z]+,\s*India\b",
        r"\b[A-Za-z]+,\s*[A-Za-z]+\s+India\b",
        r"\b[A-Za-z]+,\s*India\b",
    ]

    for line in lines:
        clean = line.strip()

        if not clean:
            continue

        if clean.lower() == "government of india":
            continue

        for pattern in location_patterns:
            match = re.search(
                pattern,
                clean,
                re.IGNORECASE,
            )

            if match:
                return match.group(0)

    return None

def extract_fields_from_text(text):
    """
    Extract structured fields from OCR text while preserving raw source values
    alongside normalized representations.
    """
    normalized_digits_text = normalize_unicode_digits(text)
    normalized_text = normalize_spaces(normalized_digits_text)

    lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    fields = {}

    name = extract_name(lines)
    if name:
        fields["name"] = name

    gender = extract_gender(normalized_text)
    if gender:
        fields["gender"] = gender

    raw_dob = extract_date_of_birth(text)
    if raw_dob:
        iso_dob = normalize_date(raw_dob)
        fields["date_of_birth_raw"] = raw_dob
        fields["date_of_birth_normalized"] = iso_dob
        fields["date_of_birth"] = iso_dob if iso_dob is not None else raw_dob

    doc_number = extract_document_number(text)
    if doc_number:
        fields["document_number"] = doc_number

    address = extract_address(lines)
    if address:
        fields["address"] = address

    return fields


def _resolve_ocr_language(language: str | None) -> tuple[str, bool]:
    req = (language or "en").strip().lower()
    if req in SUPPORTED_OCR_LANGUAGES:
        return req, False
    return "en", True


def _resolve_tesseract_lang(lang_code: str) -> tuple[str, bool]:
    tess_code = _TESSERACT_LANG_MAP.get(lang_code, "eng")
    if tess_code == "eng":
        return "eng", False
    try:
        installed = set(pytesseract.get_languages(config=""))
        if tess_code in installed:
            return f"{tess_code}+eng" if "eng" in installed else tess_code, False
    except Exception:
        pass
    return "eng", True


def ocr_image(img_cv, source_path=None, language: str = "en"):
    """Run PaddleOCR first, with Tesseract as fallback, supporting en/hi/bn safely."""
    resolved_lang, lang_fallback = _resolve_ocr_language(language)

    # Try PaddleOCR first.
    if source_path:
        paddle_result = run_paddle_ocr(source_path, lang=resolved_lang)

        if paddle_result.get("success"):
            text = paddle_result.get("text", "")
            fields = extract_fields_from_text(text)

            return {
                "text": text,
                "normalized_text": normalize_unicode_digits(text),
                "fields": fields,
                "avg_confidence": paddle_result.get("average_confidence"),
                "error": None,
                "engine": "paddleocr",
                "language_used": resolved_lang,
                "language_fallback": lang_fallback,
                "lines": paddle_result.get("lines", []),
            }

    # Fall back to Tesseract if PaddleOCR fails or does not support the requested language.
    if not TESSERACT_AVAILABLE:
        return {
            "text": "",
            "normalized_text": "",
            "fields": {},
            "avg_confidence": None,
            "error": "PaddleOCR failed and Tesseract is not installed.",
            "engine": "none",
            "language_used": resolved_lang,
            "language_fallback": lang_fallback,
            "lines": [],
        }

    try:
        pil_image = image_to_pil(img_cv)
        tess_lang, tess_fallback = _resolve_tesseract_lang(resolved_lang)

        data = pytesseract.image_to_data(
            pil_image,
            lang=tess_lang,
            output_type=Output.DICT,
        )

        confidences = []
        line_words = {}

        for i, (text_value, conf) in enumerate(
            zip(data.get("text", []), data.get("conf", []))
        ):
            text_value = text_value.strip()

            if not text_value:
                continue

            try:
                confidence = float(conf)

                if confidence >= 0:
                    confidences.append(
                        max(0.0, min(100.0, confidence)) / 100.0
                    )
            except (ValueError, TypeError):
                pass

            block_num = data.get("block_num", [0])[i]
            par_num = data.get("par_num", [0])[i]
            line_num = data.get("line_num", [0])[i]

            line_key = (block_num, par_num, line_num)

            line_words.setdefault(line_key, [])
            line_words[line_key].append(text_value)

        lines = [
            " ".join(words)
            for words in line_words.values()
            if words
        ]

        full_text = "\n".join(lines)
        fields = extract_fields_from_text(full_text)

        return {
            "text": full_text,
            "normalized_text": normalize_unicode_digits(full_text),
            "fields": fields,
            "avg_confidence": (
                float(np.mean(confidences))
                if confidences
                else None
            ),
            "error": None,
            "engine": "tesseract",
            "language_used": tess_lang,
            "language_fallback": lang_fallback or tess_fallback,
            "lines": lines,
        }

    except Exception as exc:
        return {
            "text": "",
            "normalized_text": "",
            "fields": {},
            "avg_confidence": None,
            "error": str(exc),
            "engine": "none",
            "language_used": resolved_lang,
            "language_fallback": lang_fallback,
            "lines": [],
        }
def hybrid_ocr(img_cv, source_path=None, language: str = "en"):
    if (language or "en").strip().lower() == "en":
        local_result = ocr_image(
            img_cv,
            source_path=source_path,
        )
    else:
        local_result = ocr_image(
            img_cv,
            source_path=source_path,
            language=language,
        )

    if not is_external_sarvam_enabled():
        return {
            **local_result,
            "engine": local_result.get("engine") or "none",
            "local_engine": local_result.get("engine"),
            "local_text": local_result.get("text", ""),
            "external_ocr_used": False,
            "sarvam_text": "",
            "sarvam_blocks": [],
            "sarvam_job_id": None,
            "sarvam_error": None,
        }

    sarvam_result = {
        "success": False,
        "text": "",
        "blocks": [],
        "pages": [],
        "job_id": None,
        "error": "Source path not provided.",
    }

    if source_path:
        sarvam_result = run_sarvam_digitise(
            source_path
        )

    if sarvam_result.get("success"):
        sarvam_text = sarvam_result.get("text", "")

        sarvam_fields = extract_fields_from_text(
            sarvam_text
        )

        combined_fields = dict(
            local_result.get("fields", {})
        )

        for key, value in sarvam_fields.items():
            if value:
                combined_fields[key] = value

        return {
            "text": sarvam_text,
            "fields": combined_fields,
            "avg_confidence": local_result.get(
                "avg_confidence"
            ),
            "error": None,
            "engine": "hybrid",
            "local_engine": local_result.get(
                "engine"
            ),
            "local_text": local_result.get(
                "text", ""
            ),
            "external_ocr_used": True,
            "sarvam_text": sarvam_text,
            "sarvam_blocks": sarvam_result.get(
                "blocks", []
            ),
            "sarvam_job_id": sarvam_result.get(
                "job_id"
            ),
        }

    return {
        **local_result,
        "engine": "hybrid_local_fallback",
        "external_ocr_used": False,
        "sarvam_text": "",
        "sarvam_blocks": [],
        "sarvam_job_id": sarvam_result.get(
            "job_id"
        ),
        "sarvam_error": sarvam_result.get(
            "error"
        ),
    }