import os
from pathlib import Path
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .api.routes import router as api_router
from .core.security import cleanup_expired_revoked_tokens
from .database import SessionLocal, init_db

BASE_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIR = BASE_DIR / "frontend"


def get_allowed_origins() -> list[str]:
    """Return explicit trusted CORS origins from ALLOWED_ORIGINS (never wildcard '*')."""
    raw = os.getenv("ALLOWED_ORIGINS", "")
    origins = [
        origin.strip().rstrip("/")
        for origin in raw.split(",")
        if origin.strip() and origin.strip() != "*"
    ]
    if origins:
        return origins
    return ["http://localhost:8000", "http://127.0.0.1:8000"]


app = FastAPI(
    title="ShieldX",
    description="AI-assisted document screening and identity verification prototype.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=get_allowed_origins(),
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)

@app.on_event("startup")
def startup():
    init_db()
    db = SessionLocal()
    try:
        cleanup_expired_revoked_tokens(db)
        db.commit()
    except Exception:
        db.rollback()
    finally:
        db.close()

app.include_router(api_router)

# Serve the web frontend from the same FastAPI app.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
