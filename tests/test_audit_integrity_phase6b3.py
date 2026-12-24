from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker

from backend.app.audit import AuditLog
from backend.app.audit_service import create_audit_event
from backend.app.audit_verify import verify_audit_chain
from backend.app.database import Base


@pytest.fixture()
def audit_db(tmp_path):
    db_path = tmp_path / "test_phase6b3.db"
    engine = create_engine(
        f"sqlite:///{db_path.as_posix()}",
        connect_args={"check_same_thread": False, "timeout": 30},
    )
    TestingSessionLocal = sessionmaker(
        bind=engine, autocommit=False, autoflush=False, expire_on_commit=False
    )
    Base.metadata.create_all(bind=engine)
    yield engine, TestingSessionLocal
    engine.dispose()


def test_sequential_audit_writes_and_verification(audit_db):
    _, SessionLocal = audit_db
    db = SessionLocal()
    for i in range(5):
        create_audit_event(
            db,
            action="USER_LOGIN",
            result="SUCCESS",
            actor_id=str(i + 1),
            actor_role="Analyst",
            details=f"seq={i}",
        )
    db.commit()

    assert verify_audit_chain(db=db) is True
    rows = db.query(AuditLog).order_by(AuditLog.id.asc()).all()
    assert len(rows) == 5
    assert rows[0].previous_hash is None
    for idx in range(1, len(rows)):
        assert rows[idx].previous_hash == rows[idx - 1].event_hash
    db.close()


def test_concurrent_audit_writes_produce_valid_chain(audit_db):
    _, SessionLocal = audit_db

    def worker(idx: int):
        db = SessionLocal()
        try:
            create_audit_event(
                db,
                action="DOCUMENT_SCREENING",
                result="LOW_RISK",
                request_id=f"req-concurrent-{idx}",
                actor_id=str((idx % 4) + 1),
                actor_role="Analyst",
                details=f"worker={idx}",
            )
            db.commit()
        finally:
            db.close()

    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(worker, range(18)))

    db = SessionLocal()
    rows = db.query(AuditLog).order_by(AuditLog.id.asc()).all()
    assert len(rows) == 18
    assert verify_audit_chain(db=db) is True
    db.close()


def test_modified_audit_entry_detected(audit_db):
    _, SessionLocal = audit_db
    db = SessionLocal()
    for i in range(3):
        create_audit_event(
            db,
            action="CASE_REVIEW_DECISION",
            result="Approved",
            actor_id="2",
            actor_role="Reviewer",
            details=f"note={i}",
        )
    db.commit()
    assert verify_audit_chain(db=db) is True

    # Tamper with details of middle row directly in DB
    db.execute(text("UPDATE audit_logs SET details = 'tampered' WHERE id = 2"))
    db.commit()
    assert verify_audit_chain(db=db) is False
    db.close()


def test_deleted_audit_entry_detected(audit_db):
    _, SessionLocal = audit_db
    db = SessionLocal()
    for i in range(4):
        create_audit_event(
            db,
            action="USER_LOGIN",
            result="SUCCESS",
            actor_id="1",
            actor_role="Administrator",
            details=f"entry={i}",
        )
    db.commit()
    assert verify_audit_chain(db=db) is True

    # Delete middle row directly in DB
    db.execute(text("DELETE FROM audit_logs WHERE id = 2"))
    db.commit()
    assert verify_audit_chain(db=db) is False
    db.close()


def test_reordered_and_invalid_hash_chain_detected(audit_db):
    _, SessionLocal = audit_db
    db = SessionLocal()
    for i in range(3):
        create_audit_event(
            db,
            action="USER_ROLE_UPDATED",
            result="SUCCESS",
            actor_id="1",
            actor_role="Administrator",
            details=f"step={i}",
        )
    db.commit()
    assert verify_audit_chain(db=db) is True

    # Reorder rows 2 and 3 in the database by swapping their IDs
    db.execute(text("UPDATE audit_logs SET id = 99 WHERE id = 2"))
    db.execute(text("UPDATE audit_logs SET id = 2 WHERE id = 3"))
    db.execute(text("UPDATE audit_logs SET id = 3 WHERE id = 99"))
    db.commit()
    db.expire_all()
    assert verify_audit_chain(db=db) is False

    # Restore order, then test invalid previous_hash detection
    db.execute(text("UPDATE audit_logs SET id = 99 WHERE id = 2"))
    db.execute(text("UPDATE audit_logs SET id = 2 WHERE id = 3"))
    db.execute(text("UPDATE audit_logs SET id = 3 WHERE id = 99"))
    db.commit()
    db.expire_all()
    assert verify_audit_chain(db=db) is True

    db.execute(text("UPDATE audit_logs SET previous_hash = '0000badhash' WHERE id = 3"))
    db.commit()
    db.expire_all()
    assert verify_audit_chain(db=db) is False
    db.close()


def test_transaction_rollback_preserves_chain_integrity(audit_db):
    _, SessionLocal = audit_db
    db = SessionLocal()
    create_audit_event(
        db,
        action="USER_LOGIN",
        result="SUCCESS",
        actor_id="1",
        actor_role="Administrator",
        details="committed=1",
    )
    db.commit()

    # Start a second event and roll it back
    create_audit_event(
        db,
        action="SCREENING_FAILED",
        result="FAILED",
        actor_id="2",
        actor_role="Analyst",
        details="rolled_back=1",
    )
    db.rollback()

    # Chain must still have 1 valid entry, and a new commit must chain onto it cleanly
    create_audit_event(
        db,
        action="USER_LOGOUT",
        result="SUCCESS",
        actor_id="1",
        actor_role="Administrator",
        details="committed=2",
    )
    db.commit()

    rows = db.query(AuditLog).order_by(AuditLog.id.asc()).all()
    assert len(rows) == 2
    assert [r.action for r in rows] == ["USER_LOGIN", "USER_LOGOUT"]
    assert verify_audit_chain(db=db) is True
    db.close()
