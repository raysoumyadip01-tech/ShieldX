import hashlib
import json
import re
import threading
from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import select, text

from .audit import AuditLog

_AUDIT_CHAIN_LOCK = threading.Lock()

_SENSITIVE_COMPACT_EXACT = {
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "secret",
    "token",
    "jwt",
    "authorization",
    "authheader",
    "cookie",
    "cookies",
    "setcookie",
    "apikey",
    "xapikey",
    "privatekey",
    "secretkey",
    "clientsecret",
    "subscriptionkey",
    "rawtext",
    "ocrtext",
    "documenttext",
    "documentcontent",
    "documentcontents",
    "extractedtext",
    "extractedfields",
    "filename",
    "aadhaar",
    "aadhaarnumber",
    "pan",
    "pannumber",
    "passportnumber",
    "dlnumber",
    "voteridnumber",
    "govid",
    "governmentid",
    "nationalid",
    "taxid",
    "idnumber",
    "applicantidnumber",
    "applicantname",
    "fullname",
    "dob",
    "dateofbirth",
    "applicantdob",
    "address",
    "applicantaddress",
    "panfathername",
    "fathername",
    "visanumber",
    "ssn",
}

_SENSITIVE_COMPACT_SUBSTRINGS = (
    "password",
    "passwd",
    "passphrase",
    "secret",
    "token",
    "apikey",
    "cookie",
    "authorization",
    "privatekey",
    "rawtext",
    "ocrtext",
    "documentcontent",
    "extractedtext",
    "aadhaar",
    "passportnumber",
    "pannumber",
    "dlnumber",
    "voterid",
)

_SENSITIVE_KEY_NAMES = (
    "password_hash",
    "hashed_password",
    "password",
    "passwd",
    "pwd",
    "passphrase",
    "secret_key",
    "client_secret",
    "secret",
    "access_token",
    "refresh_token",
    "id_token",
    "auth_token",
    "bearer_token",
    "session_token",
    "token",
    "jwt",
    "authorization",
    "set-cookie",
    "set_cookie",
    "cookie",
    "x-api-key",
    "x_api_key",
    "api_key",
    "apikey",
    "subscription_key",
    "private_key",
    "raw_text",
    "ocr_text",
    "document_text",
    "document_content",
    "document_contents",
    "extracted_text",
    "extracted_fields",
    "filename",
    "file_name",
    "aadhaar_number",
    "aadhaar",
    "pan_number",
    "passport_number",
    "dl_number",
    "voter_id_number",
    "government_id",
    "national_id",
    "gov_id",
    "tax_id",
    "id_number",
    "applicant_id_number",
    "applicant_name",
    "full_name",
    "date_of_birth",
    "applicant_dob",
    "dob",
    "applicant_address",
    "address",
    "pan_father_name",
    "father_name",
    "visa_number",
    "ssn",
)

_SENSITIVE_KEY_ALT = "|".join(sorted(_SENSITIVE_KEY_NAMES, key=len, reverse=True))
_SENSITIVE_KV_PATTERN = re.compile(
    rf"({_SENSITIVE_KEY_ALT})\s*([=:])\s*(?:\"[^\"]*\"|'[^']*'|[^\s;,}}]+)",
    re.IGNORECASE,
)
_BEARER_PATTERN = re.compile(r"Bearer\s+[A-Za-z0-9\-_\.]+", re.IGNORECASE)
_JWT_PATTERN = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")


def _is_sensitive_key(key) -> bool:
    compact = re.sub(r"[^a-z0-9]", "", str(key).lower())
    if compact in _SENSITIVE_COMPACT_EXACT:
        return True
    return any(sub in compact for sub in _SENSITIVE_COMPACT_SUBSTRINGS)


def _redact_string(value: str) -> str:
    cleaned = _BEARER_PATTERN.sub("Bearer [REDACTED]", value)
    cleaned = _JWT_PATTERN.sub("[REDACTED_JWT]", cleaned)
    return _SENSITIVE_KV_PATTERN.sub(
        lambda m: f"{m.group(1)}{m.group(2)}[REDACTED]", cleaned
    )


def _redact_structured(obj):
    if isinstance(obj, dict):
        sanitized = {}
        for k, v in obj.items():
            if _is_sensitive_key(k):
                sanitized[k] = "[REDACTED]"
            else:
                sanitized[k] = _redact_structured(v)
        return sanitized
    if isinstance(obj, list):
        return [_redact_structured(item) for item in obj]
    if isinstance(obj, str):
        return _redact_string(obj)
    return obj


def sanitize_audit_details(details) -> str | None:
    """Redact secrets, tokens, and identity-document PII from strings, dicts, lists, or JSON."""
    if details is None:
        return None

    if isinstance(details, (dict, list)):
        redacted = _redact_structured(details)
        return json.dumps(redacted, sort_keys=True, ensure_ascii=False)[:1000]

    raw = str(details).strip()
    if raw.startswith("{") or raw.startswith("["):
        try:
            parsed = json.loads(raw)
            redacted = _redact_structured(parsed)
            return json.dumps(redacted, sort_keys=True, ensure_ascii=False)[:1000]
        except Exception:
            pass

    return _redact_string(raw)[:1000]


def _canonical_event_data(
    event_id,
    request_id,
    actor_id,
    actor_role,
    action,
    result,
    document_hash,
    details,
    timestamp,
    previous_hash,
):
    """
    Create a deterministic representation of an audit event
    before calculating its integrity hash.
    """

    data = {
        "event_id": event_id,
        "request_id": request_id,
        "actor_id": actor_id,
        "actor_role": actor_role,
        "action": action,
        "result": result,
        "document_hash": document_hash,
        "details": details,
        "timestamp": timestamp,
        "previous_hash": previous_hash,
    }

    return json.dumps(
        data,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )


def _calculate_event_hash(canonical_data):
    return hashlib.sha256(canonical_data.encode("utf-8")).hexdigest()


def create_audit_event(
    db,
    *,
    action,
    result,
    request_id=None,
    actor_id=None,
    actor_role=None,
    document_hash=None,
    details=None,
):
    """
    Create a tamper-evident audit event with concurrency-safe hash chaining.

    Sensitive document contents should NOT be stored here.
    Only metadata and the document hash should be recorded.
    """
    with _AUDIT_CHAIN_LOCK:
        bind = db.get_bind()
        if bind is not None:
            if bind.dialect.name == "postgresql":
                db.execute(text("SELECT pg_advisory_xact_lock(84729103)"))
            elif bind.dialect.name == "sqlite" and not db.in_transaction():
                db.execute(text("BEGIN IMMEDIATE"))

        last_event = db.execute(
            select(AuditLog)
            .order_by(AuditLog.id.desc())
            .limit(1)
        ).scalar_one_or_none()

        previous_hash = last_event.event_hash if last_event else None

        event_id = uuid4().hex
        timestamp = datetime.now(timezone.utc)
        timestamp_value = timestamp.isoformat()

        safe_details = sanitize_audit_details(details)

        canonical_data = _canonical_event_data(
            event_id=event_id,
            request_id=request_id,
            actor_id=actor_id,
            actor_role=actor_role,
            action=action,
            result=result,
            document_hash=document_hash,
            details=safe_details,
            timestamp=timestamp_value,
            previous_hash=previous_hash,
        )

        event_hash = _calculate_event_hash(canonical_data)

        audit_event = AuditLog(
            event_id=event_id,
            request_id=request_id,
            actor_id=actor_id,
            actor_role=actor_role,
            action=action,
            result=result,
            document_hash=document_hash,
            details=safe_details,
            timestamp=timestamp,
            previous_hash=previous_hash,
            event_hash=event_hash,
        )

        db.add(audit_event)
        db.flush()

        return audit_event
