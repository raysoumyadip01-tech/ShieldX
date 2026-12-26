from typing import Any, Optional
from pydantic import BaseModel


class DocumentInfo(BaseModel):
    ocr_confidence: Optional[float] = None
    extracted_fields: dict[str, Any] = {}
    raw_text: str = ""


class DocumentBackInfo(BaseModel):
    provided: bool = False
    ocr_confidence: Optional[float] = None
    extracted_fields: dict[str, Any] = {}
    raw_text: str = ""
    engine: Optional[str] = None


class FaceVerification(BaseModel):
    performed: bool
    similarity: Optional[float] = None
    notes: Optional[str] = None


class CrossDocumentVerification(BaseModel):
    performed: bool
    score: Optional[int] = None
    classification: str = "Not Submitted"
    matches: list[str] = []
    mismatches: list[str] = []


class VerificationResponse(BaseModel):
    request_id: str
    status: str
    risk_score: int
    classification: str
    learned_model: Optional[dict[str, Any]] = None
    authorized_source: dict[str, Any] = {}
    document: DocumentInfo
    document_back: Optional[DocumentBackInfo] = None
    face_verification: FaceVerification
    cross_document: CrossDocumentVerification
    validation: Optional[dict[str, Any]] = None
    anomalies: list[dict[str, Any]]
    explanations: dict[str, Any]
    evidence: Optional[dict[str, Any]] = None


class HistoryItem(BaseModel):
    request_id: str
    filename: str
    risk_score: int
    classification: str
    created_at: str
    submitted_by_user_id: Optional[int] = None
    submitted_by_name: Optional[str] = None
    review_status: str = "Pending Review"
    reviewed_by_user_id: Optional[int] = None
    reviewed_by_name: Optional[str] = None
    review_reason: Optional[str] = None
    reviewed_at: Optional[str] = None


class ReviewDecisionRequest(BaseModel):
    decision: str
    reason: str


class ReviewDecisionItem(BaseModel):
    id: int
    decision: str
    reason: str
    previous_status: Optional[str] = None
    reviewer_id: int
    reviewer_name: Optional[str] = None
    reviewer_role: Optional[str] = None
    created_at: str
# ============================================================
# AUTHENTICATION
# ============================================================

class LoginRequest(BaseModel):
    username: str
    password: str


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict[str, Any]
class LearningSampleReviewRequest(BaseModel):
    label: str
    notes: str | None = None


class AdminUserCreateRequest(BaseModel):
    username: str
    email: str
    name: str
    role: str
    password: str


class AdminUserRoleUpdateRequest(BaseModel):
    role: Optional[str] = None
    is_active: Optional[bool] = None
