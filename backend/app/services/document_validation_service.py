from __future__ import annotations

import re
from datetime import date
from typing import Any

from .ocr_service import normalize_date, normalize_unicode_digits

# Categories
CAT_INFO = "INFORMATION"
CAT_REVIEW = "REVIEW_REQUIRED"
CAT_HIGH_RISK = "HIGH_RISK_INDICATOR"
CAT_UNABLE = "UNABLE_TO_VERIFY"

_DOC_TYPE_ALIASES = {
    "aadhaar": "aadhaar",
    "aadhaar card": "aadhaar",
    "aadhar": "aadhaar",
    "pan": "pan",
    "pan card": "pan",
    "passport": "passport",
    "voter id": "voter_id",
    "voter_id": "voter_id",
    "epic": "voter_id",
    "driving licence": "driving_licence",
    "driving license": "driving_licence",
    "driver's license": "driving_licence",
    "driver’s license": "driving_licence",
    "dl": "driving_licence",
}

_PAN_HOLDER_TYPES = set("PCFHATBLJG")


def canonicalize_document_type(document_type: str | None) -> str | None:
    if not document_type:
        return None
    cleaned = " ".join(str(document_type).strip().lower().split())
    return _DOC_TYPE_ALIASES.get(cleaned)


def mask_identifier(value: str | None) -> str | None:
    """Mask sensitive document numbers, leaving at most the last 4 characters visible."""
    if value is None:
        return None
    s = re.sub(r"\s+", "", str(value).strip())
    if not s:
        return None
    if len(s) <= 4:
        return "*" * len(s)
    return ("*" * (len(s) - 4)) + s[-4:]


def _norm_compare(value: Any) -> str:
    if value is None:
        return ""
    return " ".join(normalize_unicode_digits(str(value)).lower().strip().split())


def _finding(
    *,
    code: str,
    category: str,
    severity: str,
    confidence: float | None,
    message: str,
    evidence: dict[str, Any] | None = None,
    recommended_action: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "category": category,
        "severity": severity,
        "confidence": confidence,
        "message": message,
        "evidence": evidence or {},
        "recommended_action": recommended_action,
    }


def _validate_aadhaar_number(num: str) -> tuple[bool, str | None]:
    digits = re.sub(r"\D", "", normalize_unicode_digits(num))
    if len(digits) != 12:
        return False, "Aadhaar number must contain exactly 12 digits."
    if digits[0] in {"0", "1"}:
        return False, "Aadhaar number cannot start with 0 or 1."
    if len(set(digits)) == 1 or digits in {"123456789012", "012345678901"}:
        return False, "Aadhaar number matches a trivial/synthetic repeating or sequential pattern."
    return True, None


def _validate_pan_number(num: str) -> tuple[bool, str | None]:
    cleaned = re.sub(r"\s+", "", normalize_unicode_digits(num)).upper()
    if not re.fullmatch(r"[A-Z]{5}[0-9]{4}[A-Z]", cleaned):
        return False, "PAN must follow the 10-character AAAAA9999A structure."
    if cleaned[3] not in _PAN_HOLDER_TYPES:
        return False, f"PAN 4th character '{cleaned[3]}' is not a recognized holder-type code."
    if cleaned[5:9] == "0000":
        return False, "PAN numeric sequence cannot be 0000."
    return True, None


def _validate_passport_number(num: str) -> tuple[bool, str | None]:
    cleaned = re.sub(r"\s+", "", normalize_unicode_digits(num)).upper()
    if not re.fullmatch(r"[A-Z][0-9]{7}|[A-Z0-9]{6,9}", cleaned):
        return False, "Passport number does not match expected 6-9 alphanumeric structure."
    digits_only = re.sub(r"\D", "", cleaned)
    if digits_only and len(set(digits_only)) == 1:
        return False, "Passport number contains a trivial repeating digit pattern."
    return True, None


def _validate_voter_id_number(num: str) -> tuple[bool, str | None]:
    cleaned = re.sub(r"[\s\-]+", "", normalize_unicode_digits(num)).upper()
    if not re.fullmatch(r"[A-Z]{3}[0-9]{7}", cleaned):
        return False, "Voter ID (EPIC) must follow the 10-character AAA9999999 structure."
    if cleaned[3:] == "0000000" or len(set(cleaned[3:])) == 1:
        return False, "Voter ID numeric portion is a trivial repeating pattern."
    return True, None


def _validate_dl_number(num: str) -> tuple[bool, str | None]:
    cleaned = re.sub(r"[\s\-]+", "", normalize_unicode_digits(num)).upper()
    if not re.fullmatch(r"[A-Z]{2}[0-9]{2}[0-9A-Z]{4,11}", cleaned):
        return False, "Driving Licence number must start with 2-letter state code + 2-digit RTO code."
    return True, None


_DOC_RULES = {
    "aadhaar": {
        "label": "Aadhaar",
        "validator": _validate_aadhaar_number,
        "required_fields": ["name", "date_of_birth", "document_number", "gender"],
        "expects_back": True,
    },
    "pan": {
        "label": "PAN",
        "validator": _validate_pan_number,
        "required_fields": ["name", "date_of_birth", "document_number"],
        "expects_back": False,
    },
    "passport": {
        "label": "Passport",
        "validator": _validate_passport_number,
        "required_fields": ["name", "date_of_birth", "document_number"],
        "expects_back": False,
    },
    "voter_id": {
        "label": "Voter ID",
        "validator": _validate_voter_id_number,
        "required_fields": ["name", "document_number"],
        "expects_back": True,
    },
    "driving_licence": {
        "label": "Driving Licence",
        "validator": _validate_dl_number,
        "required_fields": ["name", "date_of_birth", "document_number"],
        "expects_back": True,
    },
}


def validate_document(
    *,
    document_type: str | None,
    extracted_fields: dict[str, Any] | None,
    ocr_confidence: float | None = None,
    back_extracted_fields: dict[str, Any] | None = None,
    back_provided: bool = False,
    applicant_fields: dict[str, Any] | None = None,
    submitted_doc_numbers: dict[str, str | None] | None = None,
    dates_metadata: dict[str, str | None] | None = None,
    pages_processed: int | None = None,
) -> dict[str, Any]:
    """
    Perform advisory, document-specific structural and consistency validation.
    Never claims official government verification and never invents/overwrites PII.
    """
    extracted = dict(extracted_fields or {})
    back_fields = dict(back_extracted_fields or {})
    applicant = dict(applicant_fields or {})
    submitted_nums = dict(submitted_doc_numbers or {})
    dates_meta = dict(dates_metadata or {})

    canonical_type = canonicalize_document_type(document_type)
    findings: list[dict[str, Any]] = []
    field_statuses: dict[str, str] = {}

    # Determine primary document number (OCR or submitted) and always mask for evidence
    ocr_doc_num = extracted.get("document_number")
    submitted_doc_num = (
        submitted_nums.get(canonical_type or "")
        or applicant.get("document_number")
    )
    candidate_doc_num = ocr_doc_num or submitted_doc_num
    masked_doc_num = mask_identifier(candidate_doc_num)
    masked_submitted = mask_identifier(submitted_doc_num)

    # 1. OCR Confidence & Uncertainty
    if ocr_confidence is None:
        findings.append(
            _finding(
                code="OCR_CONFIDENCE_UNAVAILABLE",
                category=CAT_UNABLE,
                severity="low",
                confidence=None,
                message="OCR confidence score was not provided by the extraction engine.",
                evidence={},
                recommended_action="Inspect extracted fields directly against the uploaded image.",
            )
        )
    elif ocr_confidence < 0.6:
        findings.append(
            _finding(
                code="LOW_OCR_CONFIDENCE",
                category=CAT_REVIEW,
                severity="medium",
                confidence=round(float(ocr_confidence), 3),
                message=f"OCR average confidence is low ({ocr_confidence:.2f}); extracted fields may contain read errors.",
                evidence={"ocr_confidence": round(float(ocr_confidence), 3)},
                recommended_action="Verify fields visually before making a review decision.",
            )
        )

    # 2. Document-Type Structural Format & Required Fields
    doc_rule = _DOC_RULES.get(canonical_type or "")
    format_valid: bool | None = None

    if not doc_rule:
        findings.append(
            _finding(
                code="DOCUMENT_TYPE_UNSPECIFIED_OR_GENERIC",
                category=CAT_INFO,
                severity="low",
                confidence=ocr_confidence,
                message="Document type was not specified or has no dedicated structural template.",
                evidence={"document_type": document_type},
                recommended_action="Confirm the document category during human review.",
            )
        )
    else:
        if candidate_doc_num:
            is_ok, err_msg = doc_rule["validator"](str(candidate_doc_num))
            format_valid = is_ok
            if is_ok:
                field_statuses["document_number"] = "format_valid"
                findings.append(
                    _finding(
                        code="DOCUMENT_NUMBER_FORMAT_VALID",
                        category=CAT_INFO,
                        severity="low",
                        confidence=ocr_confidence,
                        message=(
                            f"{doc_rule['label']} number ({masked_doc_num}) matches structural format rules. "
                            "Format validity does not prove government authenticity."
                        ),
                        evidence={"masked_document_number": masked_doc_num, "document_type": doc_rule["label"]},
                        recommended_action="Proceed with standard human visual and cross-document review.",
                    )
                )
            else:
                field_statuses["document_number"] = "invalid_format"
                findings.append(
                    _finding(
                        code="INVALID_DOCUMENT_NUMBER_FORMAT",
                        category=CAT_HIGH_RISK,
                        severity="high",
                        confidence=ocr_confidence,
                        message=f"{doc_rule['label']} number ({masked_doc_num}) failed structural validation: {err_msg}",
                        evidence={"masked_document_number": masked_doc_num, "document_type": doc_rule["label"]},
                        recommended_action="Inspect the document number carefully for tampering or OCR misread.",
                    )
                )
        else:
            field_statuses["document_number"] = "missing"
            findings.append(
                _finding(
                    code="DOCUMENT_NUMBER_MISSING",
                    category=CAT_UNABLE,
                    severity="low",
                    confidence=ocr_confidence,
                    message=f"{doc_rule['label']} number was not detected in OCR or applicant input.",
                    evidence={"document_type": doc_rule["label"]},
                    recommended_action="Manually read the document number from the image.",
                )
            )

        # Required field presence (missing != fraud)
        missing_req = [
            f for f in doc_rule["required_fields"]
            if not (extracted.get(f) or (f == "document_number" and candidate_doc_num))
        ]
        for req_f in doc_rule["required_fields"]:
            if req_f not in field_statuses:
                field_statuses[req_f] = "missing" if req_f in missing_req else "present"
        if missing_req:
            findings.append(
                _finding(
                    code="MISSING_EXPECTED_FIELDS",
                    category=CAT_UNABLE,
                    severity="low",
                    confidence=ocr_confidence,
                    message=f"Expected {doc_rule['label']} fields not extracted by OCR: {', '.join(missing_req)}.",
                    evidence={"missing_fields": missing_req},
                    recommended_action="Inspect the document image to confirm whether fields are obscured or cropped.",
                )
            )

    # 3. Date Validity, Ambiguity & Impossible Date Combinations
    today = date.today()
    raw_dob = extracted.get("date_of_birth_raw") or extracted.get("date_of_birth")
    norm_dob_str = extracted.get("date_of_birth_normalized")
    if norm_dob_str is None and raw_dob:
        norm_dob_str = normalize_date(str(raw_dob))

    if raw_dob and norm_dob_str is None:
        field_statuses["date_of_birth"] = "ambiguous"
        findings.append(
            _finding(
                code="AMBIGUOUS_DATE_OF_BIRTH",
                category=CAT_REVIEW,
                severity="medium",
                confidence=ocr_confidence,
                message=f"Extracted date of birth '{raw_dob}' is ambiguous and was not guessed.",
                evidence={"raw_date_of_birth": str(raw_dob)},
                recommended_action="Confirm day/month ordering directly from the document.",
            )
        )
    elif norm_dob_str:
        try:
            dob_dt = date.fromisoformat(norm_dob_str)
            if dob_dt > today:
                field_statuses["date_of_birth"] = "invalid"
                findings.append(
                    _finding(
                        code="FUTURE_DATE_OF_BIRTH",
                        category=CAT_HIGH_RISK,
                        severity="high",
                        confidence=ocr_confidence,
                        message="Extracted date of birth is in the future.",
                        evidence={"normalized_dob": norm_dob_str},
                        recommended_action="Flag for potential alteration or severe OCR error.",
                    )
                )
            elif (today.year - dob_dt.year) > 120:
                field_statuses["date_of_birth"] = "invalid"
                findings.append(
                    _finding(
                        code="IMPOSSIBLE_AGE_RANGE",
                        category=CAT_HIGH_RISK,
                        severity="high",
                        confidence=ocr_confidence,
                        message="Extracted date of birth implies an impossible age (>120 years).",
                        evidence={"normalized_dob": norm_dob_str},
                        recommended_action="Verify date of birth on the source document.",
                    )
                )
            else:
                field_statuses["date_of_birth"] = "valid"
        except ValueError:
            field_statuses["date_of_birth"] = "invalid"

    # Issue vs Expiry date consistency (DL / Passport / Visa)
    issue_iso = normalize_date(str(dates_meta.get("dl_issue_date") or ""))
    valid_till_iso = normalize_date(str(dates_meta.get("dl_valid_till") or ""))
    passport_exp_iso = normalize_date(str(dates_meta.get("passport_expiry") or ""))

    if issue_iso and valid_till_iso and valid_till_iso < issue_iso:
        findings.append(
            _finding(
                code="IMPOSSIBLE_ISSUE_EXPIRY_COMBINATION",
                category=CAT_HIGH_RISK,
                severity="high",
                confidence=None,
                message="Document valid-till date is earlier than the issue date.",
                evidence={"issue_date": issue_iso, "valid_till": valid_till_iso},
                recommended_action="Reject or escalate for manual verification of dates.",
            )
        )
    for exp_label, exp_iso in (("passport_expiry", passport_exp_iso), ("dl_valid_till", valid_till_iso)):
        if exp_iso:
            try:
                if date.fromisoformat(exp_iso) < today:
                    findings.append(
                        _finding(
                            code="DOCUMENT_EXPIRED",
                            category=CAT_REVIEW,
                            severity="medium",
                            confidence=None,
                            message=f"Document expiry date ({exp_iso}) is in the past.",
                            evidence={"field": exp_label, "expiry_date": exp_iso},
                            recommended_action="Confirm whether an expired document is acceptable for this screening.",
                        )
                    )
            except ValueError:
                pass

    # 4. Multi-Page Conflicting Values
    additional = extracted.get("additional_extracted_fields") or {}
    if isinstance(additional, dict) and additional:
        safe_conflicts = {}
        for k, vals in additional.items():
            if k == "document_number":
                safe_conflicts[k] = [mask_identifier(str(v)) for v in (vals or [])]
            else:
                safe_conflicts[k] = list(vals or [])
        findings.append(
            _finding(
                code="MULTIPAGE_FIELD_CONFLICT",
                category=CAT_REVIEW,
                severity="medium",
                confidence=ocr_confidence,
                message=f"Multiple pages yielded differing values for: {', '.join(sorted(additional.keys()))}.",
                evidence={"conflicts": safe_conflicts, "pages_processed": pages_processed},
                recommended_action="Review all PDF pages to determine the authoritative field values.",
            )
        )

    # 5. Front / Back Consistency
    front_back_comparison: dict[str, Any] = {
        "performed": False,
        "matches": [],
        "mismatches": [],
        "unavailable": [],
    }
    if back_provided:
        front_back_comparison["performed"] = True
        for label, key in (
            ("Name", "name"),
            ("Date of birth", "date_of_birth"),
            ("Document number", "document_number"),
            ("Address", "address"),
        ):
            fv = _norm_compare(extracted.get(key))
            bv = _norm_compare(back_fields.get(key))
            if not fv or not bv:
                front_back_comparison["unavailable"].append(label)
                continue
            if fv == bv:
                front_back_comparison["matches"].append(label)
            else:
                front_back_comparison["mismatches"].append(label)

        if front_back_comparison["mismatches"]:
            findings.append(
                _finding(
                    code="FRONT_BACK_FIELD_MISMATCH",
                    category=CAT_HIGH_RISK,
                    severity="high",
                    confidence=ocr_confidence,
                    message=(
                        "Front and back document sides contain conflicting values for: "
                        + ", ".join(front_back_comparison["mismatches"])
                    ),
                    evidence={"mismatched_fields": front_back_comparison["mismatches"]},
                    recommended_action="Escalate or reject if front and back sides belong to different documents.",
                )
            )
        elif front_back_comparison["matches"]:
            findings.append(
                _finding(
                    code="FRONT_BACK_CONSISTENT",
                    category=CAT_INFO,
                    severity="low",
                    confidence=ocr_confidence,
                    message=(
                        "Overlapping front/back fields match: "
                        + ", ".join(front_back_comparison["matches"])
                    ),
                    evidence={"matched_fields": front_back_comparison["matches"]},
                    recommended_action="No action required for front/back consistency.",
                )
            )
        else:
            findings.append(
                _finding(
                    code="FRONT_BACK_OVERLAP_UNAVAILABLE",
                    category=CAT_UNABLE,
                    severity="low",
                    confidence=ocr_confidence,
                    message="Back side was provided, but no overlapping fields were extracted on both sides.",
                    evidence={"unavailable_fields": front_back_comparison["unavailable"]},
                    recommended_action="Inspect the back-side image manually.",
                )
            )
    elif doc_rule and doc_rule["expects_back"]:
        findings.append(
            _finding(
                code="BACK_SIDE_NOT_PROVIDED",
                category=CAT_INFO,
                severity="low",
                confidence=None,
                message=f"Back side was not submitted for {doc_rule['label']}; back-side checks were skipped.",
                evidence={"document_type": doc_rule["label"]},
                recommended_action="Request back side if address or QR verification is required.",
            )
        )

    # 6. Overall Validation Status (never claims government authenticity)
    categories = {f["category"] for f in findings}
    if CAT_HIGH_RISK in categories:
        overall_status = CAT_HIGH_RISK
    elif CAT_REVIEW in categories:
        overall_status = CAT_REVIEW
    elif format_valid is True:
        overall_status = "FORMAT_VALID"
    elif CAT_UNABLE in categories:
        overall_status = CAT_UNABLE
    else:
        overall_status = CAT_INFO

    return {
        "document_type": canonical_type or document_type or "unspecified",
        "overall_status": overall_status,
        "format_valid": format_valid,
        "format_check_only": True,
        "disclaimer": "Structural format checks do not verify document authenticity against government registries.",
        "masked_identifiers": {
            "ocr_document_number": mask_identifier(ocr_doc_num),
            "submitted_document_number": masked_submitted,
        },
        "field_statuses": field_statuses,
        "front_back_comparison": front_back_comparison,
        "findings": findings,
    }
