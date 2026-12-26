import joblib
import shutil
import uuid
from pathlib import Path
from datetime import datetime, date, timedelta, timezone
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    Header,
    HTTPException,
    UploadFile,
)
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from ..database import get_db
from ..rbac import (
    Role,
    security,
    get_current_role,
    get_current_user,
    get_current_user_id,
    require_permission,
    require_user_with_permission,
    require_user_with_any_permission,
)
from ..models import (
    Screening,
    RiskFlag,
    User,
    RevokedToken,
    LearningSample,
    ModelVersion,
    ReviewDecision,
)
from ..schemas.schemas import (
    VerificationResponse,
    HistoryItem,
    LoginRequest,
    LoginResponse,
    LearningSampleReviewRequest,
    ReviewDecisionRequest,
    AdminUserCreateRequest,
    AdminUserRoleUpdateRequest,
)
from ..core.security import (
    verify_password,
    hash_password,
    create_access_token,
    decode_access_token,
    cleanup_expired_revoked_tokens,
)
from ..audit import AuditLog
from ..audit_service import create_audit_event
from ..audit_verify import verify_audit_chain
from ..services import (
    preprocess,
    ocr_service,
    anomaly_service,
    face_service,
    risk_engine,
    hash_service,
    document_validation_service,
)
from ..services import forensics_service
from ..services.model_training_service import (
    create_model_candidate,
)

from ..services.model_inference_service import (
    ModelInferenceError,
    predict_with_active_model,
)
from ..services.training_service import (
    TrainingDataError,
)
from ..utils.file_utils import (
    MAX_PDF_PAGES,
    allowed_file,
    save_upload_file_tmp,
    validate_upload_content,
)
from ..services.authorized_source_service import authorized_source_service

router = APIRouter()


# ============================================================
# AUTHENTICATION
# ============================================================

@router.post("/api/v1/auth/login", response_model=LoginResponse)
def login(
    credentials: LoginRequest,
    db: Session = Depends(get_db),
):
    user = (
        db.query(User)
        .filter(User.username == credentials.username)
        .first()
    )

    if not user or not user.is_active:
        create_audit_event(
            db,
            action="USER_LOGIN_FAILED",
            result="FAILED",
            actor_id=str(user.id) if user else "anonymous",
            actor_role=user.role if user else "UNKNOWN",
            details="reason=inactive_or_missing",
        )
        db.commit()
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password.",
        )

    if not verify_password(
        credentials.password,
        user.password_hash,
    ):
        create_audit_event(
            db,
            action="USER_LOGIN_FAILED",
            result="FAILED",
            actor_id=str(user.id),
            actor_role=user.role,
            details=f"username={user.username};reason=invalid_password",
        )
        db.commit()
        raise HTTPException(
            status_code=401,
            detail="Invalid username or password.",
        )

    create_audit_event(
        db,
        action="USER_LOGIN",
        result="SUCCESS",
        actor_id=str(user.id),
        actor_role=user.role,
        details=f"username={user.username}",
    )
    db.commit()

    access_token = create_access_token(
        user_id=user.id,
        username=user.username,
        role=user.role,
        token_version=user.token_version or 1,
    )

    return {
        "access_token": access_token,
        "token_type": "bearer",
        "user": {
            "id": user.id,
            "username": user.username,
            "email": user.email,
            "name": user.name,
            "role": user.role,
            "is_active": user.is_active,
        },
    }


@router.post("/api/v1/auth/logout")
def logout(
    credentials: HTTPAuthorizationCredentials = Depends(security),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    """Revoke the current JWT (by jti, never storing raw token) and record logout."""
    payload = decode_access_token(credentials.credentials)
    jti = payload.get("jti")
    exp_raw = payload.get("exp")
    expires_at = (
        datetime.fromtimestamp(exp_raw, tz=timezone.utc)
        if isinstance(exp_raw, (int, float))
        else None
    )
    if jti and not db.query(RevokedToken.id).filter(RevokedToken.jti == jti).first():
        db.add(
            RevokedToken(
                jti=jti,
                user_id=current_user.id,
                expires_at=expires_at,
            )
        )

    create_audit_event(
        db,
        action="USER_LOGOUT",
        result="SUCCESS",
        actor_id=str(current_user.id),
        actor_role=current_user.role,
        details=f"username={current_user.username}",
    )
    db.commit()
    return {"status": "logged_out", "user_id": current_user.id}


BASE_DIR = Path(__file__).resolve().parents[3]
UPLOAD_ROOT = BASE_DIR / "uploads"


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_field(value):
    if value is None:
        return ""

    return " ".join(
        str(value)
        .lower()
        .strip()
        .split()
    )


# ============================================================
# APPLICANT + DOCUMENT + CROSS-DOCUMENT COMPARISON
# ============================================================

def compare_documents(
    primary_fields,
    supporting_fields=None,
    applicant_fields=None,
):
    """
    Compare:

    1. Applicant-entered information
       against the primary document.

    2. Primary document
       against the supporting document.
    """

    primary_fields = primary_fields or {}
    supporting_fields = supporting_fields or {}
    applicant_fields = applicant_fields or {}

    matches = []
    mismatches = []
    unavailable = []

    # --------------------------------------------------------
    # Applicant vs Primary Document
    # --------------------------------------------------------

    applicant_checks = [
        ("Applicant name", "name"),
        ("Applicant date of birth", "date_of_birth"),
        ("Applicant document number", "document_number"),
        ("Applicant address", "address"),
    ]

    for label, key in applicant_checks:

        applicant_value = normalize_field(
            applicant_fields.get(key)
        )

        document_value = normalize_field(
            primary_fields.get(key)
        )

        # Applicant did not provide this field.
        if not applicant_value:
            continue

        # OCR could not extract this field.
        if not document_value:
            unavailable.append(
                f"{label} — document field unavailable"
            )
            continue

        # Values match.
        if applicant_value == document_value:
            matches.append(
                f"{label} matches document"
            )

        # Values do not match.
        else:
            mismatches.append(
                f"{label} mismatch — "
                f"applicant='{applicant_value}' "
                f"vs document='{document_value}'"
            )

    # --------------------------------------------------------
    # Primary Document vs Supporting Document
    # --------------------------------------------------------

    if supporting_fields:

        document_checks = [
            ("Name consistency", "name"),
            ("Date of birth consistency", "date_of_birth"),
            ("Document number linkage", "document_number"),
            ("Address consistency", "address"),
        ]

        for label, key in document_checks:

            primary_value = normalize_field(
                primary_fields.get(key)
            )

            supporting_value = normalize_field(
                supporting_fields.get(key)
            )

            # One or both fields unavailable.
            if not primary_value or not supporting_value:
                unavailable.append(
                    f"{label} — field unavailable"
                )
                continue

            # Values match.
            if primary_value == supporting_value:
                matches.append(label)

            # Values do not match.
            else:
                mismatches.append(
                    f"{label} mismatch — "
                    f"primary='{primary_value}' "
                    f"vs supporting='{supporting_value}'"
                )

    # --------------------------------------------------------
    # Verification score
    # --------------------------------------------------------

    total_checks = (
        len(matches)
        + len(mismatches)
    )

    if total_checks == 0:

        score = 0

        classification = "Unable to Verify"

    else:

        score = round(
            (len(matches) / total_checks) * 100
        )

        if score >= 75:
            classification = "Verified"

        elif score >= 50:
            classification = "Review Required"

        else:
            classification = "Mismatch Detected"

    return {
        "performed": True,
        "score": score,
        "classification": classification,
        "matches": matches,
        "mismatches": mismatches,
        "unavailable": unavailable,
    }


# ============================================================
# HEALTH
# ============================================================

@router.get("/health")
@router.get("/api/v1/health")
async def health():

    return {
        "status": "ok",
        "service": "shieldx-api",
    }


def _merge_multipage_ocr(page_results: list[dict]) -> dict:
    """
    Combine OCR outputs across PDF pages in order without silently overwriting
    existing extracted fields when multiple pages yield different values.
    """
    if not page_results:
        return {
            "text": "",
            "fields": {},
            "avg_confidence": None,
            "error": "No OCR results produced.",
            "engine": "none",
            "pages_processed": 0,
        }

    texts = [r.get("text", "") for r in page_results if (r.get("text") or "").strip()]
    confidences = [
        float(r["avg_confidence"])
        for r in page_results
        if r.get("avg_confidence") is not None
    ]

    merged_fields: dict = {}
    additional_fields: dict[str, list[str]] = {}
    for res in page_results:
        for key, value in (res.get("fields") or {}).items():
            if not value:
                continue
            if key not in merged_fields:
                merged_fields[key] = value
            elif normalize_field(merged_fields[key]) != normalize_field(value):
                extras = additional_fields.setdefault(key, [str(merged_fields[key])])
                if str(value) not in extras:
                    extras.append(str(value))

    if additional_fields:
        merged_fields["additional_extracted_fields"] = additional_fields

    engines = [r.get("engine") for r in page_results if r.get("engine")]
    return {
        "text": "\n\n".join(texts),
        "fields": merged_fields,
        "avg_confidence": (
            sum(confidences) / len(confidences) if confidences else None
        ),
        "error": None,
        "engine": engines[0] if engines else "none",
        "pages_processed": len(page_results),
    }


def _process_document_ocr(file_path: str) -> tuple[dict, object]:
    """Preprocess and run OCR across a single image or all pages of a PDF sequentially."""
    if Path(file_path).suffix.lower() == ".pdf":
        page_paths = preprocess.pdf_to_images(file_path, max_pages=MAX_PDF_PAGES)
        page_results: list[dict] = []
        primary_image = None
        for idx, page_path in enumerate(page_paths):
            prepped = preprocess.preprocess_document(page_path)
            if idx == 0:
                primary_image = prepped["image"]
            page_results.append(
                ocr_service.hybrid_ocr(prepped["image"], source_path=page_path)
            )
        return _merge_multipage_ocr(page_results), primary_image

    prepped = preprocess.preprocess_document(file_path)
    ocr_res = ocr_service.hybrid_ocr(prepped["image"], source_path=file_path)
    return ocr_res, prepped["image"]


# ============================================================
# DOCUMENT VERIFICATION
# ============================================================

async def _save_and_validate_upload(
    upload_file: UploadFile,
    temp_dir: Path,
    *,
    selfie: bool = False,
) -> str:
    """Save an uploaded file to temp_dir and validate its size, magic bytes, and MIME type."""
    try:
        saved_path = await save_upload_file_tmp(upload_file, str(temp_dir))
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc

    try:
        validate_upload_content(
            saved_path,
            upload_file.filename or "",
            upload_file.content_type,
            selfie=selfie,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return saved_path


@router.post(
    "/api/v1/verify/document",
    response_model=VerificationResponse,
)
async def verify_document(

    document: UploadFile = File(...),

    document_back: UploadFile | None = File(None),

    selfie: UploadFile | None = File(None),

    supporting_doc: UploadFile | None = File(None),

    applicant_name: str | None = Form(None),

    applicant_dob: str | None = Form(None),

    applicant_id_number: str | None = Form(None),

    applicant_address: str | None = Form(None),
document_type: str | None = Form(None),
passport_number: str | None = Form(None),
nationality: str | None = Form(None),
gender: str | None = Form(None),
passport_expiry: str | None = Form(None),
visa_number: str | None = Form(None),
visa_type: str | None = Form(None),
visa_entry_validation: str | None = Form(None),
visa_stay_duration: str | None = Form(None),
visa_expiry: str | None = Form(None),
aadhaar_number: str | None = Form(None),
voter_id_number: str | None = Form(None),
voter_state: str | None = Form(None),
pan_number: str | None = Form(None),
pan_father_name: str | None = Form(None),
dl_number: str | None = Form(None),
dl_state: str | None = Form(None),
dl_issue_date: str | None = Form(None),
dl_valid_till: str | None = Form(None),
dl_vehicle_class: str | None = Form(None),
    db: Session = Depends(get_db),
    current_user: User = Depends(require_user_with_permission("screen")),
):

    request_id = str(uuid.uuid4())

    doc_ext = Path(document.filename or "").suffix.lower().lstrip(".") or "unknown"
    create_audit_event(
        db,
        action="DOCUMENT_SUBMITTED",
        result="RECEIVED",
        request_id=request_id,
        actor_id=str(current_user.id),
        actor_role=current_user.role,
        details=f"ext={doc_ext};document_type={document_type or 'unspecified'}",
    )
    db.commit()

    # Validate applicant date of birth
    if applicant_dob:
        from datetime import date
        try:
            dob = date.fromisoformat(applicant_dob)
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail="Invalid date of birth."
            )

        if dob > date.today():
            raise HTTPException(
                status_code=400,
                detail="Date of birth cannot be in the future."
            )

    # --------------------------------------------------------
    # Validate primary document
    # --------------------------------------------------------

    if (
        not document.filename
        or not allowed_file(document.filename)
    ):
        raise HTTPException(
            status_code=400,
            detail="Unsupported document file type.",
        )

    if document_back and (
        not document_back.filename
        or not allowed_file(document_back.filename)
    ):
        raise HTTPException(
            status_code=400,
            detail="Unsupported back-side document file type.",
        )

    # --------------------------------------------------------
    # Validate selfie
    # --------------------------------------------------------

    if selfie and (
        not selfie.filename
        or not allowed_file(
            selfie.filename,
            selfie=True,
        )
    ):
        raise HTTPException(
            status_code=400,
            detail="Unsupported selfie file type.",
        )

    # --------------------------------------------------------
    # Validate supporting document
    # --------------------------------------------------------

    if supporting_doc and (
        not supporting_doc.filename
        or not allowed_file(
            supporting_doc.filename
        )
    ):
        raise HTTPException(
            status_code=400,
            detail="Unsupported supporting document file type.",
        )

    # --------------------------------------------------------
    # Temporary request directory
    # --------------------------------------------------------

    temp_dir = UPLOAD_ROOT / request_id

    temp_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    try:

        # ====================================================
        # SAVE & VALIDATE UPLOADED FILES
        # ====================================================

        doc_path = await _save_and_validate_upload(
            document,
            temp_dir,
            selfie=False,
        )

        doc_back_path = None
        if document_back:
            doc_back_path = await _save_and_validate_upload(
                document_back,
                temp_dir,
                selfie=False,
            )

        selfie_path = None
        if selfie:
            selfie_path = await _save_and_validate_upload(
                selfie,
                temp_dir,
                selfie=True,
            )

        supporting_doc_path = None
        if supporting_doc:
            supporting_doc_path = await _save_and_validate_upload(
                supporting_doc,
                temp_dir,
                selfie=False,
            )

        # ====================================================
        # DOCUMENT HASH
        # ====================================================

        document_hash = (
            hash_service.calculate_sha256(
                doc_path
            )
        )

        # ====================================================
        # PREPARE & OCR PRIMARY DOCUMENT (FRONT)
        # ====================================================

        ocr_result, primary_image = _process_document_ocr(doc_path)

        # ====================================================
        # OCR BACK-SIDE DOCUMENT (OPTIONAL, KEPT SEPARATE)
        # ====================================================

        back_ocr_payload = {
            "provided": False,
            "ocr_confidence": None,
            "extracted_fields": {},
            "raw_text": "",
            "engine": None,
        }

        if doc_back_path:
            back_ocr_result, _ = _process_document_ocr(doc_back_path)
            back_ocr_payload = {
                "provided": True,
                "ocr_confidence": back_ocr_result.get("avg_confidence"),
                "extracted_fields": back_ocr_result.get("fields", {}),
                "raw_text": back_ocr_result.get("text", ""),
                "engine": back_ocr_result.get("engine"),
            }

        # ====================================================
        # APPLICANT DATA
        # ====================================================

        applicant_fields = {

            "name": applicant_name,

            "date_of_birth": applicant_dob,

            "document_number": applicant_id_number,

            "address": applicant_address,
        }

        # ====================================================
        # CROSS-DOCUMENT VERIFICATION
        # ====================================================

        cross_document = {
            "performed": False,
            "score": None,
            "classification": "Not Submitted",
            "matches": [],
            "mismatches": [],
            "unavailable": [],
        }

        # ----------------------------------------------------
        # WITH SUPPORTING DOCUMENT
        # ----------------------------------------------------

        if supporting_doc_path:
            supporting_ocr, _ = _process_document_ocr(supporting_doc_path)

            cross_document = compare_documents(

                primary_fields=ocr_result.get(
                    "fields",
                    {},
                ),

                supporting_fields=supporting_ocr.get(
                    "fields",
                    {},
                ),

                applicant_fields=applicant_fields,
            )

        # ----------------------------------------------------
        # WITHOUT SUPPORTING DOCUMENT
        # ----------------------------------------------------

        else:

            cross_document = compare_documents(

                primary_fields=ocr_result.get(
                    "fields",
                    {},
                ),

                supporting_fields=None,

                applicant_fields=applicant_fields,
            )

        # ====================================================
        # ANOMALY / TAMPER ANALYSIS
        # ====================================================

        anomalies = (
            anomaly_service.analyze_document(
                primary_image,
                source_path=doc_path,
            )
        )

        # ====================================================
        # FACE VERIFICATION
        # ====================================================

        face_result = {
            "performed": False,
            "similarity": None,
            "notes": "Selfie not provided.",
        }

        if selfie_path:

            face_result = (
                face_service.compare_faces(
                    primary_image,
                    selfie_path,
                )
            )

        # Input size/page/pixel limits are enforced before this bounded
        # synchronous analysis. No hard timeout is claimed: Python threads
        # cannot be safely cancelled once native analysis has started.
        forensic_result = {
            "status": "NOT_RUN", "overall_status": "UNABLE_TO_VERIFY", "forensic_score": None,
            "confidence": None, "coverage": {}, "signals": [],
            "limitations": ["Forensic analysis did not complete."],
        }
        try:
            forensic_result = forensics_service.analyze_document_forensics(
                source_path=doc_path,
                ocr_text=None,
            )
            forensic_result = {**forensic_result, "status": "SUCCESS" if forensic_result.get("overall_status") == "LOW_CONCERN" else ("NEGATIVE" if forensic_result.get("overall_status") in {"REVIEW_REQUIRED", "HIGH_RISK_INDICATOR"} else "UNAVAILABLE")}
        except Exception:
            forensic_result = {
                "status": "ERROR", "overall_status": "UNABLE_TO_VERIFY", "forensic_score": None,
                "confidence": None, "coverage": {"signals_errored": ["execution"]},
                "signals": [], "limitations": ["Forensic analysis was unavailable or exceeded its time limit."],
            }

        # ====================================================
        # DOCUMENT INTELLIGENCE & VALIDATION ENGINE
        # ====================================================

        validation_result = document_validation_service.validate_document(
            document_type=document_type,
            extracted_fields=ocr_result.get("fields", {}),
            ocr_confidence=ocr_result.get("avg_confidence"),
            back_extracted_fields=back_ocr_payload.get("extracted_fields", {}),
            back_provided=back_ocr_payload["provided"],
            applicant_fields=applicant_fields,
            submitted_doc_numbers={
                "aadhaar": aadhaar_number,
                "pan": pan_number,
                "passport": passport_number,
                "voter_id": voter_id_number,
                "driving_licence": dl_number,
            },
            dates_metadata={
                "passport_expiry": passport_expiry,
                "dl_issue_date": dl_issue_date,
                "dl_valid_till": dl_valid_till,
                "visa_expiry": visa_expiry,
            },
            pages_processed=ocr_result.get("pages_processed"),
        )

        # Persist only a small allowlist of OCR fields; identifiers are masked
        # and raw OCR text is intentionally excluded from canonical evidence.
        ocr_fields = ocr_result.get("fields", {}) or {}
        safe_ocr_fields = {
            key: (document_validation_service.mask_identifier(str(value)) if key in {"document_number", "aadhaar_number", "pan_number", "passport_number", "voter_id_number", "dl_number"} else value)
            for key, value in ocr_fields.items()
            if key in {"name", "date_of_birth", "date_of_birth_normalized", "gender", "document_type", "document_number", "aadhaar_number", "pan_number", "passport_number", "voter_id_number", "dl_number", "address"}
            and value is not None and isinstance(value, (str, int, float, bool))
        }
        evidence = {
            "schema_version": 1,
            "processing": {"status": "SUCCESS", "forensics_execution": "synchronous_with_input_resource_limits"},
            "ocr": {"status": "SUCCESS" if ocr_result.get("avg_confidence") is not None else "UNAVAILABLE", "confidence": ocr_result.get("avg_confidence"), "extracted_fields": safe_ocr_fields},
            "validation": {"status": ("UNAVAILABLE" if validation_result.get("overall_status") == "UNABLE_TO_VERIFY" else ("NEGATIVE" if validation_result.get("overall_status") in {"REVIEW_REQUIRED", "HIGH_RISK_INDICATOR"} else "SUCCESS")), "result": validation_result},
            "anomaly": {"status": ("UNAVAILABLE" if anomalies.get("anomaly_score") is None else ("NEGATIVE" if anomalies.get("anomaly_score", 0) > 0 else "SUCCESS")), "score": anomalies.get("anomaly_score"), "indicators": anomalies.get("indicators", [])},
            "forensics": forensic_result,
            "face_comparison": {
                "status": ("NOT_RUN" if not selfie_path else ("SUCCESS" if face_result.get("performed") else "UNAVAILABLE")),
                "performed": bool(face_result.get("performed")),
                "similarity": face_result.get("similarity"),
                "outcome": "SIMILARITY_MEASURED" if face_result.get("performed") and face_result.get("similarity") is not None else ("UNAVAILABLE" if selfie_path else "NOT_PERFORMED"),
                "notes": face_result.get("notes"),
                "limitations": ["SSIM image similarity is not biometric identity verification; no match threshold is asserted."],
            },
        }

        # ====================================================
        # RISK FUSION
        # ====================================================

        risk = risk_engine.score(

            ocr_confidence=ocr_result.get(
                "avg_confidence"
            ),

            anomaly_score=anomalies.get(
                "anomaly_score"
            ),

            face_similarity=face_result.get(
                "similarity"
            ),

            cross_document=cross_document,

            validation_result=validation_result,
        )

        # ====================================================
        # ACTIVE ML MODEL INFERENCE
        # ====================================================

        learned_prediction = None

        try:
            learned_prediction = predict_with_active_model(
                db=db,
                risk_score=risk["risk_score"],
                ocr_confidence=ocr_result.get(
                    "avg_confidence"
                ),
                face_similarity=face_result.get(
                    "similarity"
                ),
                anomaly_score=anomalies.get(
                    "anomaly_score"
                ),
            )

        except ModelInferenceError as exc:
            # The learned model is an optional enhancement.
            # Never allow a model-loading/prediction problem
            # to break the primary ShieldX screening pipeline.
            learned_prediction = {
                "status": "unavailable",
                "reason": str(exc),
            }
        # ====================================================
        # AUTHORIZED SOURCE VERIFICATION
        # ====================================================

        authorized_source = {
            "provider": "DigiLocker",
            "status": "NOT_CONFIGURED",
            "verified": False,
            "reference": None,
            "message": (
                "DigiLocker authorized-source verification is not "
                "configured. No government-source verification was performed."
            ),
            "data": {},
        }

        try:
            authorized_source = (
                authorized_source_service.verify_document(
                    document_type=document_type,
                    document_number=applicant_id_number,
                    name=applicant_name,
                    dob=applicant_dob,
                )
            )
        except Exception as exc:
            # Authorized-source verification is optional.
            # Never allow it to break the primary ShieldX pipeline.
            authorized_source = {
                "provider": "DigiLocker",
                "status": "ERROR",
                "verified": False,
                "reference": None,
                "message": (
                    "Authorized-source verification was unavailable."
                ),
                "data": {
                    "error": str(exc),
                },
            }
        # ====================================================
        # API RESULT
        # ====================================================

        result = {

            "request_id": request_id,

            "status": "completed",

            "authorized_source": authorized_source,

            "risk_score": risk[
                "risk_score"
            ],

            "classification": risk[
                "classification"
            ],

            "learned_model": learned_prediction,

            "document": {

                "ocr_confidence": ocr_result.get(
                    "avg_confidence"
                ),

                "extracted_fields": ocr_result.get(
                    "fields",
                    {},
                ),

                "raw_text": ocr_result.get(
                    "text",
                    "",
                ),
            },

            "document_back": back_ocr_payload,

            "face_verification": {

                "performed": face_result.get(
                    "performed",
                    False,
                ),

                "similarity": face_result.get(
                    "similarity"
                ),

                "notes": face_result.get(
                    "notes"
                ),
            },

            "cross_document": cross_document,

            "validation": validation_result,

            "anomalies": anomalies.get(
                "indicators",
                [],
            ),

            "explanations": risk[
                "explanations"
            ],
            "evidence": evidence,
        }

        # ====================================================
        # DATABASE SCREENING RECORD
        # ====================================================

        screening = Screening(

            request_id=request_id,

            filename=document.filename,

            risk_score=risk[
                "risk_score"
            ],

            classification=risk[
                "classification"
            ],

            document_hash=document_hash,

            ocr_confidence=ocr_result.get(
                "avg_confidence"
            ),

            face_similarity=face_result.get(
                "similarity"
            ),

            anomaly_score=anomalies.get(
                "anomaly_score"
            ),
            submitted_by_user_id=current_user.id,
            review_status="Pending Review",
            verification_data={
                "document_type": document_type,
                "passport_number": document_validation_service.mask_identifier(passport_number),
                "nationality": nationality,
                "gender": gender,
                "passport_expiry": passport_expiry,
                "visa_number": document_validation_service.mask_identifier(visa_number),
                "visa_type": visa_type,
                "visa_entry_validation": visa_entry_validation,
                "visa_stay_duration": visa_stay_duration,
                "visa_expiry": visa_expiry,
                "aadhaar_number": document_validation_service.mask_identifier(aadhaar_number),
                "voter_id_number": document_validation_service.mask_identifier(voter_id_number),
                "voter_state": voter_state,
                "pan_number": document_validation_service.mask_identifier(pan_number),
                "pan_father_name": pan_father_name,
                "dl_number": document_validation_service.mask_identifier(dl_number),
                "dl_state": dl_state,
                "dl_issue_date": dl_issue_date,
                "dl_valid_till": dl_valid_till,
                "dl_vehicle_class": dl_vehicle_class,
                "validation": validation_result,
                "evidence": evidence,
                "document_back": {
                    "provided": back_ocr_payload["provided"],
                    "ocr_confidence": back_ocr_payload["ocr_confidence"],
                    "extracted_fields": back_ocr_payload["extracted_fields"],
                    "engine": back_ocr_payload["engine"],
                },
            },
        )

        db.add(screening)

        db.flush()

        # ====================================================
        # CONTINUOUS LEARNING - PRIVATE SAMPLE CAPTURE
        # ====================================================

        learning_sample = LearningSample(
            screening_id=screening.id,
            risk_score=risk["risk_score"],
            classification=risk["classification"],
            ocr_confidence=ocr_result.get(
                "avg_confidence"
            ),
            face_similarity=face_result.get(
                "similarity"
            ),
            anomaly_score=anomalies.get(
                "anomaly_score"
            ),
        )

        db.add(learning_sample)

        # ====================================================
        # ANOMALY RISK FLAGS
        # ====================================================

        for item in anomalies.get(
            "indicators",
            [],
        ):

            db.add(
                RiskFlag(

                    screening_id=screening.id,

                    flag_type=item.get(
                        "type",
                        "anomaly",
                    ),

                    severity=(
                        "high"
                        if item.get(
                            "score",
                            0,
                        ) >= 0.7
                        else "medium"
                    ),

                    description=item.get(
                        "explanation",
                        "Anomaly indicator detected.",
                    ),
                )
            )

        # ====================================================
        # RISK EXPLANATION FLAGS
        # ====================================================

        for reason in risk[
            "explanations"
        ].get(
            "reasons",
            [],
        ):

            db.add(
                RiskFlag(

                    screening_id=screening.id,

                    flag_type="risk_reason",

                    severity=(
                        "high"
                        if risk[
                            "risk_score"
                        ] > 70
                        else "medium"
                    ),

                    description=reason,
                )
            )

        # ====================================================
        # AUDIT LOG
        # ====================================================

        create_audit_event(
            db,
            action="DOCUMENT_SCREENING",
            result=risk["classification"],
            request_id=request_id,
            actor_id=str(current_user.id),
            actor_role=current_user.role,
            document_hash=document_hash,
            details=(
                f"risk_score={risk['risk_score']};"
                f"classification={risk['classification']}"
            ),
        )

        # ====================================================
        # COMMIT
        # ====================================================

        db.commit()

        return result
        return result

    # ========================================================
    # HTTP EXCEPTION
    # ========================================================

    except HTTPException as exc:

        db.rollback()
        create_audit_event(
            db,
            action="SCREENING_FAILED",
            result="FAILED",
            request_id=request_id,
            actor_id=str(current_user.id),
            actor_role=current_user.role,
            details=f"status={exc.status_code}",
        )
        db.commit()

        raise

    except ValueError as exc:

        db.rollback()
        create_audit_event(
            db,
            action="SCREENING_FAILED",
            result="FAILED",
            request_id=request_id,
            actor_id=str(current_user.id),
            actor_role=current_user.role,
            details="status=400;reason=validation_or_render_error",
        )
        db.commit()

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    # ========================================================
    # GENERAL ERROR
    # ========================================================

    except Exception as exc:

        db.rollback()
        create_audit_event(
            db,
            action="SCREENING_FAILED",
            result="FAILED",
            request_id=request_id,
            actor_id=str(current_user.id),
            actor_role=current_user.role,
            details=f"error={type(exc).__name__}",
        )
        db.commit()

        raise HTTPException(
            status_code=500,
            detail="Document processing failed. Please verify the uploaded files and try again.",
        ) from exc

    # ========================================================
    # CLEAN TEMPORARY FILES
    # ========================================================

    finally:

        shutil.rmtree(
            temp_dir,
            ignore_errors=True,
        )


# ============================================================
# SCREENING HISTORY
# ============================================================

@router.get(
    "/api/v1/screenings",
    response_model=list[HistoryItem],
)
def screenings(

    limit: int = 20,

    db: Session = Depends(get_db),

    current_user: User = Depends(
        require_user_with_any_permission("screen", "review", "audit")
    ),

):

    query = db.query(Screening)

    if current_user.role == Role.ANALYST.value:
        query = query.filter(
            Screening.submitted_by_user_id == current_user.id
        )

    rows = (
        query
        .order_by(
            Screening.created_at.desc()
        )
        .limit(
            min(
                max(limit, 1),
                100,
            )
        )
        .all()
    )

    return [

        HistoryItem(

            request_id=r.request_id,

            filename=r.filename,

            risk_score=r.risk_score,

            classification=r.classification,

            created_at=r.created_at.isoformat(),

            submitted_by_user_id=r.submitted_by_user_id,

            submitted_by_name=(
                r.submitted_by.name if r.submitted_by else None
            ),

            review_status=r.review_status or "Pending Review",

            reviewed_by_user_id=r.reviewed_by_user_id,

            reviewed_by_name=(
                r.reviewed_by.name if r.reviewed_by else None
            ),

            review_reason=r.review_reason,

            reviewed_at=(
                r.reviewed_at.isoformat() if r.reviewed_at else None
            ),
        )

        for r in rows
    ]
# ============================================================
# SCREENING DETAIL
# ============================================================

@router.get(
    "/api/v1/screenings/{request_id}"
)
def screening_detail(
    request_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_user_with_any_permission("screen", "review", "audit")
    ),
):
    screening = (
        db.query(Screening)
        .filter(
            Screening.request_id == request_id
        )
        .first()
    )

    if not screening:
        raise HTTPException(
            status_code=404,
            detail="Screening not found."
        )

    if (
        current_user.role == Role.ANALYST.value
        and screening.submitted_by_user_id != current_user.id
    ):
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access this screening."
        )

    flags = (
        db.query(RiskFlag)
        .filter(
            RiskFlag.screening_id == screening.id
        )
        .all()
    )

    decisions = (
        db.query(ReviewDecision)
        .filter(ReviewDecision.screening_id == screening.id)
        .order_by(ReviewDecision.created_at.desc(), ReviewDecision.id.desc())
        .all()
    )

    return {
        "request_id": screening.request_id,
        "status": "completed",
        "filename": screening.filename,
        "risk_score": screening.risk_score,
        "classification": screening.classification,
        "document_hash": screening.document_hash,
        "ocr_confidence": screening.ocr_confidence,
        "face_similarity": screening.face_similarity,
        "anomaly_score": screening.anomaly_score,
        "submitted_by_user_id": screening.submitted_by_user_id,
        "submitted_by_name": (
            screening.submitted_by.name if screening.submitted_by else None
        ),
        "review_status": screening.review_status or "Pending Review",
        "reviewed_by_user_id": screening.reviewed_by_user_id,
        "reviewed_by_name": (
            screening.reviewed_by.name if screening.reviewed_by else None
        ),
        "review_reason": screening.review_reason,
        "reviewed_at": (
            screening.reviewed_at.isoformat()
            if screening.reviewed_at
            else None
        ),
        "review_history": [
            {
                "id": d.id,
                "decision": d.decision,
                "reason": d.reason,
                "previous_status": d.previous_status,
                "reviewer_id": d.reviewer_id,
                "reviewer_name": d.reviewer.name if d.reviewer else None,
                "reviewer_role": d.reviewer.role if d.reviewer else None,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in decisions
        ],
        "document_back": (
            (screening.verification_data or {}).get("document_back")
        ),
        "validation": (
            (screening.verification_data or {}).get("validation")
        ),
        "evidence": (screening.verification_data or {}).get("evidence"),
        "created_at": (
            screening.created_at.isoformat()
            if screening.created_at
            else None
        ),
        "risk_flags": [
            {
                "type": flag.flag_type,
                "severity": flag.severity,
                "description": flag.description,
            }
            for flag in flags
        ],
    }


@router.get("/api/v1/screenings/{request_id}/export")
def export_screening_json(
    request_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_user_with_any_permission("screen", "review", "audit")
    ),
):
    screening = db.query(Screening).filter(Screening.request_id == request_id).first()
    if not screening:
        raise HTTPException(status_code=404, detail="Screening not found.")
    if current_user.role == Role.ANALYST.value and screening.submitted_by_user_id != current_user.id:
        raise HTTPException(status_code=403, detail="You are not authorized to access this screening.")

    data = screening.verification_data or {}
    raw = data.get("evidence") if isinstance(data, dict) else None
    modules = ("ocr", "validation", "anomaly", "forensics", "face_comparison")
    evidence = {"schema_version": 1}
    scalar_fields = {"status", "confidence", "score", "similarity", "performed", "outcome", "overall_status"}
    for module in modules:
        item = raw.get(module) if isinstance(raw, dict) else None
        evidence[module] = ({k: item[k] for k in scalar_fields if isinstance(item, dict) and k in item and isinstance(item[k], (str, int, float, bool, type(None)))}
                            if isinstance(item, dict) else {"status": "UNAVAILABLE"})
        if evidence[module].get("status") not in {"SUCCESS", "NEGATIVE", "UNAVAILABLE", "ERROR", "NOT_RUN"}:
            evidence[module]["status"] = "UNAVAILABLE"
    create_audit_event(
        db, action="SCREENING_REPORT_EXPORTED", result="SUCCESS",
        request_id=screening.request_id, actor_id=str(current_user.id),
        actor_role=current_user.role,
        details={"case_id": screening.request_id, "format": "json", "masked": True},
    )
    db.commit()
    return {
        "case_id": screening.request_id,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "pii_masked": True,
        "result": {"risk_score": screening.risk_score, "classification": screening.classification,
                   "review_status": screening.review_status, "created_at": screening.created_at.isoformat() if screening.created_at else None},
        "evidence": evidence if evidence is not None else {"status": "UNAVAILABLE", "reason": "Persisted evidence is unavailable."},
    }


# ============================================================
# HUMAN REVIEW DECISION (PERSISTENT)
# ============================================================

ALLOWED_REVIEW_DECISIONS = {
    "approved": "Approved",
    "rejected": "Rejected",
    "requires further verification": "Requires Further Verification",
    "escalated": "Requires Further Verification",
}


@router.post("/api/v1/screenings/{request_id}/review")
def submit_screening_review(
    request_id: str,
    payload: ReviewDecisionRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_user_with_permission("review")),
):
    """
    Record an authorized human review decision on a screening case.
    Persists both the current case status and an immutable decision history entry.
    """
    screening = (
        db.query(Screening)
        .filter(Screening.request_id == request_id)
        .first()
    )
    if not screening:
        raise HTTPException(
            status_code=404,
            detail="Screening not found.",
        )

    raw_decision = (payload.decision or "").strip().lower()
    canonical_decision = ALLOWED_REVIEW_DECISIONS.get(raw_decision)
    if not canonical_decision:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid review decision. Allowed values: "
                "Approved, Rejected, Requires Further Verification."
            ),
        )

    clean_reason = (payload.reason or "").strip()
    if len(clean_reason) < 3:
        raise HTTPException(
            status_code=400,
            detail="A review reason/comment (at least 3 characters) is required.",
        )

    previous_status = screening.review_status or "Pending Review"
    if previous_status == canonical_decision and canonical_decision in {"Approved", "Rejected"}:
        raise HTTPException(
            status_code=409,
            detail=f"Case is already marked as {canonical_decision}.",
        )

    latest_decision = (
        db.query(ReviewDecision)
        .filter(ReviewDecision.screening_id == screening.id)
        .order_by(ReviewDecision.created_at.desc(), ReviewDecision.id.desc())
        .first()
    )
    if (
        latest_decision is not None
        and latest_decision.reviewer_id == current_user.id
        and latest_decision.decision == canonical_decision
        and latest_decision.reason == clean_reason
    ):
        raise HTTPException(
            status_code=409,
            detail="Duplicate review decision already recorded.",
        )

    now_dt = datetime.now(timezone.utc)
    decision_row = ReviewDecision(
        screening_id=screening.id,
        reviewer_id=current_user.id,
        decision=canonical_decision,
        reason=clean_reason,
        previous_status=previous_status,
        created_at=now_dt,
    )
    db.add(decision_row)

    screening.review_status = canonical_decision
    screening.reviewed_by_user_id = current_user.id
    screening.review_reason = clean_reason
    screening.reviewed_at = now_dt

    create_audit_event(
        db,
        action="CASE_REVIEW_DECISION",
        result=canonical_decision,
        request_id=request_id,
        actor_id=str(current_user.id),
        actor_role=current_user.role,
        document_hash=screening.document_hash,
        details=f"previous={previous_status};decision={canonical_decision}",
    )

    db.commit()
    db.refresh(decision_row)
    db.refresh(screening)

    history = (
        db.query(ReviewDecision)
        .filter(ReviewDecision.screening_id == screening.id)
        .order_by(ReviewDecision.created_at.desc(), ReviewDecision.id.desc())
        .all()
    )

    return {
        "request_id": screening.request_id,
        "review_status": screening.review_status,
        "reviewed_by_user_id": screening.reviewed_by_user_id,
        "reviewed_by_name": current_user.name,
        "review_reason": screening.review_reason,
        "reviewed_at": screening.reviewed_at.isoformat() if screening.reviewed_at else None,
        "decision_entry": {
            "id": decision_row.id,
            "decision": decision_row.decision,
            "reason": decision_row.reason,
            "previous_status": decision_row.previous_status,
            "reviewer_id": current_user.id,
            "reviewer_name": current_user.name,
            "reviewer_role": current_user.role,
            "created_at": decision_row.created_at.isoformat(),
        },
        "review_history": [
            {
                "id": d.id,
                "decision": d.decision,
                "reason": d.reason,
                "previous_status": d.previous_status,
                "reviewer_id": d.reviewer_id,
                "reviewer_name": d.reviewer.name if d.reviewer else None,
                "reviewer_role": d.reviewer.role if d.reviewer else None,
                "created_at": d.created_at.isoformat() if d.created_at else None,
            }
            for d in history
        ],
    }
def _serialize_review_history(decisions: list[ReviewDecision]) -> list[dict]:
    """Serialize ReviewDecision rows in reverse chronological order."""
    return [
        {
            "id": d.id,
            "decision": d.decision,
            "reason": d.reason,
            "previous_status": d.previous_status,
            "reviewer_id": d.reviewer_id,
            "reviewer_name": d.reviewer.name if d.reviewer else None,
            "reviewer_role": d.reviewer.role if d.reviewer else None,
            "created_at": d.created_at.isoformat() if d.created_at else None,
        }
        for d in decisions
    ]


@router.get("/api/v1/screenings/{request_id}/reviews")
def list_screening_reviews(
    request_id: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(
        require_user_with_any_permission("screen", "review", "audit")
    ),
):
    """Return the persisted human review decision history for a screening case."""
    screening = (
        db.query(Screening)
        .filter(Screening.request_id == request_id)
        .first()
    )
    if not screening:
        raise HTTPException(
            status_code=404,
            detail="Screening not found.",
        )

    if (
        current_user.role == Role.ANALYST.value
        and screening.submitted_by_user_id != current_user.id
    ):
        raise HTTPException(
            status_code=403,
            detail="You are not authorized to access this screening.",
        )

    decisions = (
        db.query(ReviewDecision)
        .filter(ReviewDecision.screening_id == screening.id)
        .order_by(ReviewDecision.created_at.desc(), ReviewDecision.id.desc())
        .all()
    )
    return {
        "request_id": screening.request_id,
        "review_status": screening.review_status or "Pending Review",
        "review_history": _serialize_review_history(decisions),
    }


# ============================================================
# LEARNING SAMPLE REVIEW
# ============================================================

@router.get(
    "/api/v1/learning-samples"
)
def learning_samples(
    db: Session = Depends(get_db),
    role: Role = Depends(require_permission("review")),
):
    """
    Return learning samples waiting for human review.
    """

    samples = (
        db.query(LearningSample)
        .filter(
            LearningSample.is_reviewed == False
        )
        .order_by(
            LearningSample.created_at.desc()
        )
        .all()
    )

    return [
        {
            "id": sample.id,
            "screening_id": sample.screening_id,
            "risk_score": sample.risk_score,
            "classification": sample.classification,
            "ocr_confidence": sample.ocr_confidence,
            "face_similarity": sample.face_similarity,
            "anomaly_score": sample.anomaly_score,
            "reviewer_label": sample.reviewer_label,
            "reviewer_notes": sample.reviewer_notes,
            "is_reviewed": sample.is_reviewed,
            "is_training_eligible": sample.is_training_eligible,
            "used_for_training": sample.used_for_training,
            "created_at": (
                sample.created_at.isoformat()
                if sample.created_at
                else None
            ),
        }
        for sample in samples
    ]


# ============================================================
# REVIEW A LEARNING SAMPLE
# ============================================================

@router.patch(
    "/api/v1/learning-samples/{sample_id}/review"
)
def review_learning_sample(
    sample_id: int,
    review_data: LearningSampleReviewRequest,
    db: Session = Depends(get_db),
    role: Role = Depends(require_permission("review")),
    reviewer_id: int = Depends(get_current_user_id),
):
    """
    Human reviewer evaluates a learning sample.

    Approved labels become eligible for future model training.
    """

    sample = (
        db.query(LearningSample)
        .filter(
            LearningSample.id == sample_id
        )
        .first()
    )
    reviewer = (
        db.query(User)
        .filter(
            User.id == reviewer_id,
            User.is_active.is_(True),
        )
        .first()
    )

    if not reviewer:
        raise HTTPException(
            status_code=401,
            detail="Authenticated reviewer account is not active.",
        )

    if not sample:
        raise HTTPException(
            status_code=404,
            detail="Learning sample not found.",
        )

    if sample.is_reviewed:
        raise HTTPException(
            status_code=400,
            detail="Learning sample has already been reviewed.",
        )

    # --------------------------------------------------------
    # Validate reviewer label
    # --------------------------------------------------------

    allowed_labels = {
        "VERIFIED",
        "HIGH_RISK",
        "MISMATCH_DETECTED",
        "REVIEW_REQUIRED",
    }

    label = review_data.label.strip().upper()

    if label not in allowed_labels:
        raise HTTPException(
            status_code=400,
            detail=(
                "Invalid reviewer label. "
                "Allowed labels: "
                "VERIFIED, HIGH_RISK, "
                "MISMATCH_DETECTED, REVIEW_REQUIRED."
            ),
        )

    # --------------------------------------------------------
    # Update review information
    # --------------------------------------------------------

    sample.reviewer_label = label

    sample.reviewer_id = reviewer.id

    sample.reviewer_notes = (
        review_data.notes.strip()
        if review_data.notes
        else None
    )

    sample.is_reviewed = True

    sample.is_training_eligible = True

    sample.used_for_training = False

    sample.reviewed_at = datetime.now(timezone.utc)

    create_audit_event(
        db,
        action="LEARNING_SAMPLE_REVIEWED",
        result=sample.reviewer_label or "REVIEWED",
        actor_id=str(reviewer.id),
        actor_role=reviewer.role,
        details=f"sample_id={sample.id};screening_id={sample.screening_id}",
    )

    db.commit()

    db.refresh(sample)

    return {
        "message": "Learning sample reviewed successfully.",
        "sample_id": sample.id,
        "screening_id": sample.screening_id,
        "reviewer_label": sample.reviewer_label,
        "reviewer_notes": sample.reviewer_notes,
        "is_reviewed": sample.is_reviewed,
        "is_training_eligible": sample.is_training_eligible,
        "used_for_training": sample.used_for_training,
        "reviewed_at": (
            sample.reviewed_at.isoformat()
            if sample.reviewed_at
            else None
        ),
    }
# ============================================================
# DASHBOARD STATISTICS
# ============================================================

@router.get(
    "/api/v1/dashboard/stats"
)
def dashboard_stats(
    current_user: User = Depends(
        require_user_with_any_permission("screen", "review", "audit")
    ),
    db: Session = Depends(get_db),
):
    base_query = db.query(Screening)
    if current_user.role == Role.ANALYST.value:
        base_query = base_query.filter(
            Screening.submitted_by_user_id == current_user.id
        )

    total = base_query.with_entities(func.count(Screening.id)).scalar() or 0

    high = (
        base_query.with_entities(func.count(Screening.id))
        .filter(Screening.risk_score > 70)
        .scalar()
        or 0
    )

    review = (
        base_query.with_entities(func.count(Screening.id))
        .filter(Screening.risk_score.between(31, 70))
        .scalar()
        or 0
    )

    low = (
        base_query.with_entities(func.count(Screening.id))
        .filter(Screening.risk_score <= 30)
        .scalar()
        or 0
    )

    return {

        "total": total,

        "high_risk": high,

        "review_required": review,

        "low_risk": low,
    }
# ============================================================
# MODEL TRAINING
# ============================================================

@router.post(
    "/api/v1/training/run"
)
def run_training(
    current_user: User = Depends(
        require_user_with_permission("admin")
    ),
    db: Session = Depends(get_db),
):
    """
    Train a new candidate model from reviewed learning samples.

    Training is protected by the admin permission and will never
    automatically activate the resulting model.
    """

    try:

        result = create_model_candidate(
            db
        )

        # Do not expose the actual sklearn model object
        # through the API response.
        result.pop(
            "model",
            None,
        )

        create_audit_event(
            db,
            action="MODEL_TRAINING_RUN",
            result="SUCCESS",
            actor_id=str(current_user.id),
            actor_role=current_user.role,
            details=f"version={result.get('version')};samples={result.get('training_samples')}",
        )

        db.commit()

        return {
            "status": "candidate_created",
            "message": (
                "Training completed successfully. "
                "The model remains a candidate and "
                "has not been activated."
            ),
            **result,
        }

    except TrainingDataError as exc:

        db.rollback()

        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:

        db.rollback()

        raise HTTPException(
            status_code=500,
            detail=(
                f"Training failed: {exc}"
            ),
        ) from exc
    # ============================================================
    # MODEL ACTIVATION
    # ============================================================

@router.post(
    "/api/v1/training/models/{model_version_id}/activate"
)
def activate_model(
    model_version_id: int,
    current_user: User = Depends(
        require_user_with_permission("admin")
    ),
    db: Session = Depends(get_db),
):
    """
    Activate an approved candidate model.

    Only administrators can activate a model.

    The currently active model is retired before the
    selected candidate becomes active.
    """

    # ---------------------------------------------------------
    # FIND CANDIDATE MODEL
    # ---------------------------------------------------------

    model_version = (
        db.query(ModelVersion)
        .filter(
            ModelVersion.id == model_version_id
        )
        .first()
    )

    if not model_version:
        raise HTTPException(
            status_code=404,
            detail="Model version not found.",
        )

    # ---------------------------------------------------------
    # VERIFY MODEL IS A CANDIDATE
    # ---------------------------------------------------------

    if model_version.status != "candidate":
        raise HTTPException(
            status_code=400,
            detail=(
                "Only candidate models can be activated."
            ),
        )

    # ---------------------------------------------------------
    # VERIFY ARTIFACT EXISTS
    # ---------------------------------------------------------

    if not model_version.artifact_path:
        raise HTTPException(
            status_code=400,
            detail=(
                "Model candidate has no artifact path."
            ),
        )

    artifact_path = Path(
        model_version.artifact_path
    ).resolve()

    # ---------------------------------------------------------
    # SECURITY: ARTIFACT MUST STAY INSIDE MODEL DIRECTORY
    # ---------------------------------------------------------

    model_directory = (
        Path(__file__)
        .resolve()
        .parents[2]
        / "models"
    ).resolve()

    try:
        artifact_path.relative_to(
            model_directory
        )
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail=(
                "Model artifact is outside the "
                "ShieldX model directory."
            ),
        )

    # ---------------------------------------------------------
    # VERIFY ARTIFACT EXISTS AND IS A FILE
    # ---------------------------------------------------------

    if not artifact_path.exists():
        raise HTTPException(
            status_code=400,
            detail=(
                "Model artifact does not exist."
            ),
        )

    if not artifact_path.is_file():
        raise HTTPException(
            status_code=400,
            detail=(
                "Model artifact is not a file."
            ),
        )

    # ---------------------------------------------------------
    # VERIFY MODEL CAN ACTUALLY BE LOADED
    # ---------------------------------------------------------

    try:
        joblib.load(
            artifact_path
        )
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=(
                "Model artifact could not be loaded: "
                f"{exc}"
            ),
        ) from exc

    # ---------------------------------------------------------
    # RETIRE CURRENT ACTIVE MODEL
    # ---------------------------------------------------------

    active_models = (
        db.query(ModelVersion)
        .filter(
            ModelVersion.status == "active"
        )
        .all()
    )

    for active_model in active_models:

        active_model.status = "retired"

    # ---------------------------------------------------------
    # ACTIVATE SELECTED MODEL
    # ---------------------------------------------------------

    model_version.status = "active"

    model_version.activated_at = datetime.now(
        timezone.utc
    )

    create_audit_event(
        db,
        action="MODEL_ACTIVATED",
        result="SUCCESS",
        actor_id=str(current_user.id),
        actor_role=current_user.role,
        details=f"model_version_id={model_version.id};version={model_version.version}",
    )

    db.commit()

    db.refresh(
        model_version
    )

    return {
        "status": "active",
        "message": (
            "Model activated successfully."
        ),
        "model_version_id": model_version.id,
        "version": model_version.version,
        "model_type": model_version.model_type,
        "artifact_path": model_version.artifact_path,
        "activated_at": model_version.activated_at,
    }
# ============================================================
# MODEL ROLLBACK
# ============================================================

@router.post(
    "/api/v1/training/models/{model_version_id}/rollback"
)
def rollback_model(
    model_version_id: int,
    current_user: User = Depends(
        require_user_with_permission("admin")
    ),
    db: Session = Depends(get_db),
):
    """
    Roll back from the selected active model to the
    most recently activated retired model.

    Only administrators can perform rollback.
    """

    # ---------------------------------------------------------
    # FIND CURRENT MODEL
    # ---------------------------------------------------------

    current_model = (
        db.query(ModelVersion)
        .filter(
            ModelVersion.id == model_version_id
        )
        .first()
    )

    if not current_model:
        raise HTTPException(
            status_code=404,
            detail="Model version not found.",
        )

    # ---------------------------------------------------------
    # MODEL MUST CURRENTLY BE ACTIVE
    # ---------------------------------------------------------

    if current_model.status != "active":
        raise HTTPException(
            status_code=400,
            detail=(
                "Only the currently active model "
                "can be rolled back."
            ),
        )

    # ---------------------------------------------------------
    # FIND MOST RECENT RETIRED MODEL
    # ---------------------------------------------------------

    previous_model = (
        db.query(ModelVersion)
        .filter(
            ModelVersion.status == "retired",
            ModelVersion.activated_at.isnot(None),
        )
        .order_by(
            ModelVersion.activated_at.desc()
        )
        .first()
    )

    if not previous_model:
        raise HTTPException(
            status_code=400,
            detail=(
                "No previous retired model is available "
                "for rollback."
            ),
        )

    # ---------------------------------------------------------
    # VERIFY PREVIOUS ARTIFACT EXISTS
    # ---------------------------------------------------------

    if not previous_model.artifact_path:
        raise HTTPException(
            status_code=400,
            detail=(
                "Previous model has no artifact path."
            ),
        )

    previous_artifact = Path(
        previous_model.artifact_path
    )

    if not previous_artifact.exists():
        raise HTTPException(
            status_code=400,
            detail=(
                "Previous model artifact does not exist."
            ),
        )

    # ---------------------------------------------------------
    # RETIRE CURRENT MODEL
    # ---------------------------------------------------------

    current_model.status = "retired"

    # ---------------------------------------------------------
    # RESTORE PREVIOUS MODEL
    # ---------------------------------------------------------

    previous_model.status = "active"

    previous_model.activated_at = datetime.now(
        timezone.utc
    )

    create_audit_event(
        db,
        action="MODEL_ROLLBACK",
        result="SUCCESS",
        actor_id=str(current_user.id),
        actor_role=current_user.role,
        details=(
            f"from_model_id={current_model.id};"
            f"to_model_id={previous_model.id};"
            f"version={previous_model.version}"
        ),
    )

    db.commit()

    db.refresh(
        previous_model
    )

    return {
        "status": "rollback_completed",
        "message": (
            "Model rollback completed successfully."
        ),
        "active_model_version_id": (
            previous_model.id
        ),
        "active_version": (
            previous_model.version
        ),
        "artifact_path": (
            previous_model.artifact_path
        ),
        "activated_at": (
            previous_model.activated_at
        ),
    }


# ============================================================
# USER & ROLE MANAGEMENT (ADMINISTRATOR ONLY)
# ============================================================

_ALLOWED_USER_ROLES = {
    Role.ADMINISTRATOR.value,
    Role.ANALYST.value,
    Role.REVIEWER.value,
    Role.AUDITOR.value,
}


@router.get("/api/v1/admin/users")
def list_users(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_user_with_permission("admin")),
):
    """List workspace users without exposing password hashes."""
    users = db.query(User).order_by(User.id.asc()).all()
    return [
        {
            "id": u.id,
            "username": u.username,
            "email": u.email,
            "name": u.name,
            "role": u.role,
            "is_active": u.is_active,
            "created_at": u.created_at.isoformat() if u.created_at else None,
        }
        for u in users
    ]


@router.post("/api/v1/admin/users", status_code=201)
def create_user(
    payload: AdminUserCreateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_user_with_permission("admin")),
):
    """Create a new workspace user and record an administrative audit event."""
    username = (payload.username or "").strip()
    email = (payload.email or "").strip()
    name = (payload.name or "").strip()
    role_val = (payload.role or "").strip()

    if not username or not email or not name or len(payload.password or "") < 6:
        raise HTTPException(
            status_code=400,
            detail="Username, email, name, and a password (at least 6 characters) are required.",
        )

    if role_val not in _ALLOWED_USER_ROLES:
        raise HTTPException(
            status_code=400,
            detail="Invalid role. Allowed roles: Administrator, Analyst, Reviewer, Auditor.",
        )

    existing = (
        db.query(User)
        .filter(or_(User.username == username, User.email == email))
        .first()
    )
    if existing:
        raise HTTPException(
            status_code=409,
            detail="A user with that username or email already exists.",
        )

    new_user = User(
        username=username,
        email=email,
        name=name,
        role=role_val,
        password_hash=hash_password(payload.password),
        is_active=True,
    )
    db.add(new_user)
    db.flush()

    create_audit_event(
        db,
        action="USER_CREATED",
        result="SUCCESS",
        actor_id=str(current_user.id),
        actor_role=current_user.role,
        details=f"target_user_id={new_user.id};username={new_user.username};role={new_user.role}",
    )
    db.commit()
    db.refresh(new_user)

    return {
        "id": new_user.id,
        "username": new_user.username,
        "email": new_user.email,
        "name": new_user.name,
        "role": new_user.role,
        "is_active": new_user.is_active,
        "created_at": new_user.created_at.isoformat() if new_user.created_at else None,
    }


@router.patch("/api/v1/admin/users/{user_id}/role")
def update_user_role(
    user_id: int,
    payload: AdminUserRoleUpdateRequest,
    db: Session = Depends(get_db),
    current_user: User = Depends(require_user_with_permission("admin")),
):
    """Update a user's role or active status and record an immutable audit event."""
    target = db.query(User).filter(User.id == user_id).first()
    if not target:
        raise HTTPException(status_code=404, detail="User not found.")

    if payload.role is None and payload.is_active is None:
        raise HTTPException(status_code=400, detail="No role or status change provided.")

    previous_role = target.role
    previous_active = target.is_active

    if payload.role is not None:
        new_role = payload.role.strip()
        if new_role not in _ALLOWED_USER_ROLES:
            raise HTTPException(
                status_code=400,
                detail="Invalid role. Allowed roles: Administrator, Analyst, Reviewer, Auditor.",
            )
        if target.id == current_user.id and new_role != Role.ADMINISTRATOR.value:
            raise HTTPException(
                status_code=400,
                detail="Administrators cannot downgrade their own role.",
            )
        target.role = new_role

    if payload.is_active is not None:
        if target.id == current_user.id and not payload.is_active:
            raise HTTPException(
                status_code=400,
                detail="Administrators cannot deactivate their own account.",
            )
        target.is_active = payload.is_active

    if target.role != previous_role:
        target.token_version = (target.token_version or 1) + 1
        create_audit_event(
            db,
            action="USER_ROLE_UPDATED",
            result="SUCCESS",
            actor_id=str(current_user.id),
            actor_role=current_user.role,
            details=f"target_user_id={target.id};from={previous_role};to={target.role}",
        )

    if target.is_active != previous_active:
        target.token_version = (target.token_version or 1) + 1
        create_audit_event(
            db,
            action="USER_STATUS_UPDATED",
            result="ACTIVE" if target.is_active else "DISABLED",
            actor_id=str(current_user.id),
            actor_role=current_user.role,
            details=f"target_user_id={target.id};is_active={target.is_active}",
        )

    db.commit()
    db.refresh(target)

    return {
        "id": target.id,
        "username": target.username,
        "email": target.email,
        "name": target.name,
        "role": target.role,
        "is_active": target.is_active,
    }


@router.post("/api/v1/admin/tokens/cleanup")
def cleanup_revoked_tokens_endpoint(
    db: Session = Depends(get_db),
    current_user: User = Depends(require_user_with_permission("admin")),
):
    """Delete expired RevokedToken records while preserving active revocations."""
    deleted_count = cleanup_expired_revoked_tokens(db)
    create_audit_event(
        db,
        action="REVOKED_TOKENS_CLEANUP",
        result="SUCCESS",
        actor_id=str(current_user.id),
        actor_role=current_user.role,
        details=f"deleted_expired={deleted_count}",
    )
    db.commit()
    return {"status": "cleaned", "deleted_expired": deleted_count}


# ============================================================
# AUDIT TRAIL (READ-ONLY FOR AUDITOR & ADMINISTRATOR)
# ============================================================

def _require_audit_reader(
    current_user: User = Depends(require_user_with_any_permission("audit", "admin")),
) -> User:
    if current_user.role not in {Role.AUDITOR.value, Role.ADMINISTRATOR.value}:
        raise HTTPException(
            status_code=403,
            detail=f"Role '{current_user.role}' is not authorized to read global audit logs.",
        )
    return current_user


def _parse_audit_bound(value: str | None, *, end_of_day: bool = False) -> datetime | None:
    if not value:
        return None
    raw = value.strip()
    if not raw:
        return None
    try:
        if len(raw) == 10:
            parsed_date = date.fromisoformat(raw)
            dt = datetime(
                parsed_date.year,
                parsed_date.month,
                parsed_date.day,
                23 if end_of_day else 0,
                59 if end_of_day else 0,
                59 if end_of_day else 0,
                999999 if end_of_day else 0,
                tzinfo=timezone.utc,
            )
            return dt
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid date/time filter '{value}'. Use ISO format (YYYY-MM-DD).",
        ) from exc


@router.get("/api/v1/audit/logs")
def list_audit_logs(
    page: int = 1,
    page_size: int = 25,
    q: str | None = None,
    action: str | None = None,
    actor_role: str | None = None,
    result: str | None = None,
    request_id: str | None = None,
    date_from: str | None = None,
    date_to: str | None = None,
    db: Session = Depends(get_db),
    current_user: User = Depends(_require_audit_reader),
):
    """
    Read-only, paginated, filterable audit trail for Auditors and Administrators.
    Never exposes raw document contents, passwords, tokens, or API keys.
    """
    safe_page = max(page, 1)
    safe_page_size = min(max(page_size, 1), 100)

    query = db.query(AuditLog)

    if action and action != "All":
        query = query.filter(AuditLog.action == action.strip())
    if actor_role and actor_role != "All":
        query = query.filter(AuditLog.actor_role == actor_role.strip())
    if result and result != "All":
        query = query.filter(AuditLog.result == result.strip())
    if request_id and request_id.strip():
        query = query.filter(AuditLog.request_id == request_id.strip())

    dt_from = _parse_audit_bound(date_from, end_of_day=False)
    dt_to = _parse_audit_bound(date_to, end_of_day=True)
    if dt_from is not None:
        query = query.filter(AuditLog.timestamp >= dt_from)
    if dt_to is not None:
        query = query.filter(AuditLog.timestamp <= dt_to)

    if q and q.strip():
        term = f"%{q.strip()}%"
        matching_user_ids = [
            str(u.id)
            for u in db.query(User.id)
            .filter(or_(User.name.ilike(term), User.username.ilike(term)))
            .all()
        ]
        filters = [
            AuditLog.event_id.ilike(term),
            AuditLog.request_id.ilike(term),
            AuditLog.actor_id.ilike(term),
            AuditLog.actor_role.ilike(term),
            AuditLog.action.ilike(term),
            AuditLog.result.ilike(term),
            AuditLog.details.ilike(term),
        ]
        if matching_user_ids:
            filters.append(AuditLog.actor_id.in_(matching_user_ids))
        query = query.filter(or_(*filters))

    total = query.count()
    total_pages = max((total + safe_page_size - 1) // safe_page_size, 1)
    offset = (safe_page - 1) * safe_page_size

    rows = (
        query.order_by(AuditLog.timestamp.desc(), AuditLog.id.desc())
        .offset(offset)
        .limit(safe_page_size)
        .all()
    )

    numeric_actor_ids = {
        int(r.actor_id)
        for r in rows
        if r.actor_id and r.actor_id.isdigit()
    }
    user_map: dict[str, str] = {}
    if numeric_actor_ids:
        for u in db.query(User).filter(User.id.in_(numeric_actor_ids)).all():
            user_map[str(u.id)] = u.name

    all_total = db.query(func.count(AuditLog.id)).scalar() or 0
    screenings_logged = (
        db.query(func.count(AuditLog.id))
        .filter(AuditLog.action.in_(["DOCUMENT_SUBMITTED", "DOCUMENT_SCREENING", "SCREENING_FAILED"]))
        .scalar()
        or 0
    )
    human_decisions = (
        db.query(func.count(AuditLog.id))
        .filter(AuditLog.action == "CASE_REVIEW_DECISION")
        .scalar()
        or 0
    )
    auth_events = (
        db.query(func.count(AuditLog.id))
        .filter(AuditLog.action.in_(["USER_LOGIN", "USER_LOGIN_FAILED", "USER_LOGOUT"]))
        .scalar()
        or 0
    )
    admin_events = (
        db.query(func.count(AuditLog.id))
        .filter(
            AuditLog.action.in_(
                [
                    "USER_CREATED",
                    "USER_ROLE_UPDATED",
                    "USER_STATUS_UPDATED",
                    "MODEL_TRAINING_RUN",
                    "MODEL_ACTIVATED",
                    "MODEL_ROLLBACK",
                ]
            )
        )
        .scalar()
        or 0
    )

    available_actions = sorted(
        {a[0] for a in db.query(AuditLog.action).distinct().all() if a[0]}
    )
    available_roles = sorted(
        {r[0] for r in db.query(AuditLog.actor_role).distinct().all() if r[0]}
    )
    available_results = sorted(
        {res[0] for res in db.query(AuditLog.result).distinct().all() if res[0]}
    )

    return {
        "items": [
            {
                "event_id": r.event_id,
                "request_id": r.request_id,
                "actor_id": r.actor_id,
                "actor_name": user_map.get(r.actor_id, r.actor_id or "System"),
                "actor_role": r.actor_role,
                "action": r.action,
                "result": r.result,
                "document_hash": r.document_hash,
                "details": r.details,
                "timestamp": (
                    (
                        r.timestamp.replace(tzinfo=timezone.utc)
                        if r.timestamp.tzinfo is None
                        else r.timestamp.astimezone(timezone.utc)
                    ).isoformat()
                    if r.timestamp
                    else None
                ),
            }
            for r in rows
        ],
        "total": total,
        "page": safe_page,
        "page_size": safe_page_size,
        "total_pages": total_pages,
        "summary": {
            "total_events": all_total,
            "screenings_logged": screenings_logged,
            "human_decisions": human_decisions,
            "auth_events": auth_events,
            "admin_events": admin_events,
        },
        "available_actions": available_actions,
        "available_roles": available_roles,
        "available_results": available_results,
    }


@router.get("/api/v1/audit/verify")
def verify_audit_integrity(
    db: Session = Depends(get_db),
    current_user: User = Depends(_require_audit_reader),
):
    """Verify the SHA-256 hash chain integrity of persisted audit logs."""
    total = db.query(func.count(AuditLog.id)).scalar() or 0
    passed = verify_audit_chain(db=db)
    return {
        "verified": bool(passed),
        "total_events": total,
    }
