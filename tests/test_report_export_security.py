import json
import uuid

from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.audit import AuditLog
from backend.app.core.security import create_access_token, hash_password
from backend.app.database import Base, get_db
from backend.app.main import app
from backend.app.models import Screening, User


def test_export_roles_ownership_allowlist_and_audit(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'export.db').as_posix()}")
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    db = Session()
    users = [User(username=r.lower(), email=f'{r.lower()}@x.test', name=r, role=r,
                  password_hash=hash_password('test-password'), is_active=True)
             for r in ('Administrator', 'Analyst', 'Reviewer', 'Auditor', 'Unprivileged')]
    db.add_all(users); db.commit()
    for u in users: db.refresh(u)
    secret = 'Applicant Secret Name 9876543210'
    case = Screening(request_id='export-case', filename='raw-file.jpg', risk_score=76,
        classification='HIGH_RISK', submitted_by_user_id=users[1].id,
        verification_data={'evidence': {'ocr': {'status':'SUCCESS','confidence':0.83,
          'extracted_fields': {'name':secret,'document_number':secret}, 'raw_text':secret},
          'forensics': {'status':'ERROR','score':None,'signals':[{'address':secret,'message':secret}]},
          'anomaly': {'status':'NOT_RUN','score':None}, 'validation': {'status':'UNAVAILABLE'},
          'face_comparison': {'status':'NOT_RUN','performed':False,'similarity':None},
          'extra_unreviewed': {'status':'SUCCESS','name':secret}}})
    db.add(case); db.commit(); db.close()
    def override():
        session=Session()
        try: yield session
        finally: session.close()
    app.dependency_overrides[get_db]=override
    client=TestClient(app)
    try:
        path='/api/v1/screenings/export-case/export'
        assert client.get(path).status_code == 401
        for u in users:
            token=create_access_token(user_id=u.id,username=u.username,role=u.role)
            res=client.get(path,headers={'Authorization':f'Bearer {token}'})
            if u.role == 'Unprivileged':
                assert res.status_code == 403
                continue
            if u.role=='Analyst':
                assert res.status_code == 200
            else: assert res.status_code == 200
            body=res.text
            assert secret not in body
            data=res.json()
            assert 'extra_unreviewed' not in data['evidence']
            assert data['evidence']['forensics']['status']=='ERROR'
            assert data['evidence']['validation']['status']=='UNAVAILABLE'
            assert data['evidence']['anomaly']['status']=='NOT_RUN'
        analyst_token=create_access_token(user_id=users[1].id,username=users[1].username,role='Analyst')
        other=Screening(request_id='other-case',filename='x',risk_score=1,classification='LOW_RISK',submitted_by_user_id=users[2].id)
        session=Session();session.add(other);session.commit();session.close()
        assert client.get('/api/v1/screenings/other-case/export',headers={'Authorization':f'Bearer {analyst_token}'}).status_code==403
        db=Session(); events=db.query(AuditLog).filter(AuditLog.action=='SCREENING_REPORT_EXPORTED').all()
        assert len(events)==4 and all(secret not in (e.details or '') for e in events)
        db.close()
    finally:
        app.dependency_overrides.clear(); engine.dispose()
