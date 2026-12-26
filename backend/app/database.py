import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

BASE_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DB = BASE_DIR / "shieldx.db"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{DEFAULT_DB.as_posix()}")

if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgres://", "postgresql+psycopg2://", 1
    )
elif DATABASE_URL.startswith("postgresql://"):
    DATABASE_URL = DATABASE_URL.replace(
        "postgresql://", "postgresql+psycopg2://", 1
    )

connect_args = (
    {"check_same_thread": False, "timeout": 30}
    if DATABASE_URL.startswith("sqlite")
    else {}
)

engine = create_engine(DATABASE_URL, connect_args=connect_args, pool_pre_ping=True)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)

if "Base" not in globals():
    class Base(DeclarativeBase):
        pass

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def _ensure_screening_ownership_column():
    """Safely add submitted_by_user_id to existing screenings tables without data loss."""
    inspector = inspect(engine)
    if not inspector.has_table("screenings"):
        return

    existing_cols = {col["name"] for col in inspector.get_columns("screenings")}
    if "submitted_by_user_id" not in existing_cols:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "ALTER TABLE screenings ADD COLUMN submitted_by_user_id INTEGER REFERENCES users(id)"
                )
            )
            conn.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_screenings_submitted_by_user_id ON screenings (submitted_by_user_id)"
                )
            )


def _ensure_screening_review_columns():
    """Safely add human-review columns to existing screenings tables without data loss."""
    inspector = inspect(engine)
    if not inspector.has_table("screenings"):
        return

    existing_cols = {col["name"] for col in inspector.get_columns("screenings")}
    statements = []
    if "review_status" not in existing_cols:
        statements.append(
            "ALTER TABLE screenings ADD COLUMN review_status VARCHAR(40) NOT NULL DEFAULT 'Pending Review'"
        )
    if "reviewed_by_user_id" not in existing_cols:
        statements.append(
            "ALTER TABLE screenings ADD COLUMN reviewed_by_user_id INTEGER REFERENCES users(id)"
        )
        statements.append(
            "CREATE INDEX IF NOT EXISTS ix_screenings_reviewed_by_user_id ON screenings (reviewed_by_user_id)"
        )
    if "review_reason" not in existing_cols:
        statements.append("ALTER TABLE screenings ADD COLUMN review_reason TEXT")
    if "reviewed_at" not in existing_cols:
        statements.append("ALTER TABLE screenings ADD COLUMN reviewed_at TIMESTAMP")

    if statements:
        with engine.begin() as conn:
            for stmt in statements:
                conn.execute(text(stmt))


def _ensure_user_token_version_column():
    """Safely add token_version to existing users tables without data loss."""
    inspector = inspect(engine)
    if not inspector.has_table("users"):
        return

    existing_cols = {col["name"] for col in inspector.get_columns("users")}
    if "token_version" not in existing_cols:
        with engine.begin() as conn:
            conn.execute(
                text(
                    "ALTER TABLE users ADD COLUMN token_version INTEGER NOT NULL DEFAULT 1"
                )
            )


def init_db():
    from . import models  # noqa
    from . import audit  # noqa
    Base.metadata.create_all(bind=engine)
    # Initialize the singleton policy row idempotently on both supported dialects.
    from sqlalchemy.dialects.sqlite import insert as sqlite_insert
    from sqlalchemy.dialects.postgresql import insert as postgres_insert
    from .models import WorkspaceSettings
    if inspect(engine).has_table(WorkspaceSettings.__tablename__):
        with engine.begin() as conn:
            insert = sqlite_insert if engine.dialect.name == "sqlite" else postgres_insert
            conn.execute(insert(WorkspaceSettings.__table__).values(id=1, version=1, anonymize_exports=True).on_conflict_do_nothing(index_elements=["id"]))
    _ensure_screening_ownership_column()
    _ensure_screening_review_columns()
    _ensure_user_token_version_column()
