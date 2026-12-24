# ShieldX — AI-Based Fake Identity & Document Screening System (SIH 26188)

ShieldX is a full-stack identity and document screening system built for **Smart India Hackathon (SIH) Problem Statement 26188** (AI-Based Fake Identity & Document Screening System for SSB). It combines multi-engine OCR, image anomaly heuristics, optional face comparison, explainable risk scoring, role-based access control (RBAC), persistent human review decisions, and a tamper-evident SHA-256 hash-chained audit trail.

> **Important:** AI risk scores are strictly advisory. Newly submitted cases remain `Pending Review` until an authorized human Reviewer or Administrator records a decision.

---

## Current Implementation Status

- **Phase 1–3 (Core Screening, Hybrid OCR, Risk Engine, Auth & RBAC):** Implemented with FastAPI, SQLAlchemy, JWT authentication, and role-based permissions (`Administrator`, `Analyst`, `Reviewer`, `Auditor`).
- **Phase 4 (Persistent Human Review & Decision Management):** Implemented with `ReviewDecision` history, `Pending Review` default status, duplicate-decision guards, Analyst case-ownership enforcement, and confirmation UI.
- **Phase 5 (Complete Audit Trail & Accountability):** Implemented with server-side `AuditLog` events across auth, screening, review, and admin actions, SHA-256 hash-chain verification (`audit_verify.py`), secret redaction, and a paginated/filterable read-only Auditor dashboard.
- **Phase 6A (Security Hardening):** Implemented persistent JWT revocation (`revoked_tokens` by `jti` + `User.token_version` invalidation on role/status change) and strict `ALLOWED_ORIGINS` CORS configuration.
- **Pending Verification:** Real end-to-end OCR execution (`PaddleOCR`, `Sarvam AI`, `Tesseract`, `scikit-image`, `OpenCV` face cascade) is still pending in an environment with all native OCR/CV dependencies installed; current automated tests stub those imports in `tests/conftest.py`.

---

## Technology Stack & Architecture

- **Backend:** Python 3.11+, FastAPI, Uvicorn, SQLAlchemy 2.0, Pydantic
- **Auth & Security:** PyJWT (`HS256`), `pwdlib` (Argon2), persistent `revoked_tokens` + `token_version`, RBAC
- **Database:** SQLite (local development) / PostgreSQL (`DATABASE_URL` via `psycopg`)
- **Document & Vision Pipeline:** OpenCV, Pillow, `pdf2image`, PaddleOCR, Sarvam AI, Tesseract OCR, `scikit-image`
- **Frontend:** Role-specific HTML/CSS/JS dashboard served directly by FastAPI (`frontend/index.html`)
- **Deployment:** Docker & Docker Compose (`backend/Dockerfile`, `docker-compose.yml`)

```text
Browser (Role-Specific Dashboard)
   |  JWT Bearer Auth + Explicit CORS (ALLOWED_ORIGINS)
   v
FastAPI (backend/app/main.py & routes.py)
   +--> RBAC & Revocation Check (rbac.py, RevokedToken)
   +--> Upload Validation (file_utils.py: 10 MB, magic bytes, MIME)
   +--> Preprocessing, Hybrid OCR, Anomaly, Face, Risk Engine
   +--> Human Review & Decision History (ReviewDecision)
   +--> Hash-Chained Audit Trail (AuditLog, audit_service.py)
   v
SQLAlchemy -> SQLite (local) / PostgreSQL (production)
```

---

## Project Folder Structure

```text
.
├── backend/
│   ├── app/
│   │   ├── api/routes.py          # Auth, screening, review, admin, audit endpoints
│   │   ├── core/security.py       # Argon2 password hashing & JWT creation/decoding
│   │   ├── schemas/schemas.py     # Pydantic request/response schemas
│   │   ├── services/              # OCR, preprocessing, anomaly, face, risk, ML services
│   │   ├── utils/file_utils.py    # Upload size, signature, and MIME validation
│   │   ├── audit.py               # AuditLog SQLAlchemy model
│   │   ├── audit_service.py       # Append-only hash-chained audit writer & sanitizer
│   │   ├── audit_verify.py        # SHA-256 audit chain integrity verifier
│   │   ├── database.py            # Engine, session, and non-destructive init_db()
│   │   ├── main.py                # FastAPI app, CORS, static frontend mount
│   │   ├── models.py              # Screening, ReviewDecision, User, RevokedToken, etc.
│   │   └── rbac.py                # Role permissions & DB-backed get_current_user
│   ├── Dockerfile
│   └── requirements.txt
├── frontend/
│   ├── index.html                 # ShieldX web dashboard
│   ├── script.js
│   └── style.css
├── tests/
│   ├── conftest.py                # Test env setup & optional OCR/CV import stubs
│   ├── test_api.py
│   ├── test_review_decisions.py   # Phase 4 tests
│   ├── test_audit_trail.py        # Phase 5 tests
│   └── test_security_phase6a.py   # Phase 6A tests
├── .env.example                   # Safe environment variable template
├── .gitignore
├── docker-compose.yml
└── README.md
```

---

## Environment Variables

Copy `.env.example` to `.env` locally (never commit `.env`):

```env
DATABASE_URL=postgresql+psycopg://USER:PASSWORD@HOST:5432/DBNAME
JWT_SECRET_KEY=CHANGE_THIS_TO_A_LONG_RANDOM_SECRET
JWT_EXPIRE_MINUTES=60
ALLOWED_ORIGINS=http://localhost:8000,http://127.0.0.1:8000
SARVAM_API_KEY=YOUR_SARVAM_API_KEY
```

---

## Local Setup (Windows / Python)

```powershell
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r backend\requirements.txt
copy .env.example .env
uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

- **Dashboard:** http://127.0.0.1:8000
- **API Docs (Swagger):** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health

Run tests:

```powershell
python -m pytest -v
```

---

## Docker Setup

```powershell
docker compose up --build
```

Then open `http://localhost:8000` (or `http://localhost:8000/docs` for API documentation).
