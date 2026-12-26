import importlib
import sys
import types


def _install_fake_psycopg2(monkeypatch):
    fake = types.ModuleType("psycopg2")
    fake.__version__ = "2.9.9"
    fake.paramstyle = "pyformat"
    fake.apilevel = "2.0"
    fake.threadsafety = 2
    fake.Error = Exception
    fake.DatabaseError = Exception
    fake.InterfaceError = Exception
    fake.OperationalError = Exception
    fake.ProgrammingError = Exception
    fake.DataError = Exception
    fake.IntegrityError = Exception
    fake.InternalError = Exception
    fake.NotSupportedError = Exception
    fake.Binary = bytes

    extras = types.ModuleType("psycopg2.extras")
    extras.register_uuid = lambda *args, **kwargs: None
    extras.register_default_json = lambda *args, **kwargs: None
    extras.register_default_jsonb = lambda *args, **kwargs: None
    extras.Json = lambda x: x

    extensions = types.ModuleType("psycopg2.extensions")
    extensions.register_adapter = lambda *args, **kwargs: None
    extensions.register_type = lambda *args, **kwargs: None
    extensions.UNICODE = object()
    extensions.UNICODEARRAY = object()

    fake.extras = extras
    fake.extensions = extensions
    monkeypatch.setitem(sys.modules, "psycopg2", fake)
    monkeypatch.setitem(sys.modules, "psycopg2.extras", extras)
    monkeypatch.setitem(sys.modules, "psycopg2.extensions", extensions)


def test_postgres_and_postgresql_urls_convert_to_psycopg2_and_sqlite_fallback(
    monkeypatch,
):
    import backend.app.database as db_mod

    original_base = db_mod.Base
    _install_fake_psycopg2(monkeypatch)

    try:
        # 1. postgres:// -> postgresql+psycopg2://
        monkeypatch.setenv("DATABASE_URL", "postgres://u:p@db-host:5432/shieldx")
        importlib.reload(db_mod)
        assert db_mod.Base is original_base
        assert db_mod.DATABASE_URL == "postgresql+psycopg2://u:p@db-host:5432/shieldx"
        assert db_mod.engine.dialect.name == "postgresql"
        assert db_mod.engine.dialect.driver == "psycopg2"
        assert db_mod.connect_args == {}
        db_mod.engine.dispose()

        # 2. postgresql:// -> postgresql+psycopg2://
        monkeypatch.setenv("DATABASE_URL", "postgresql://u:p@db-host:5432/shieldx")
        importlib.reload(db_mod)
        assert db_mod.Base is original_base
        assert db_mod.DATABASE_URL == "postgresql+psycopg2://u:p@db-host:5432/shieldx"
        assert db_mod.engine.dialect.name == "postgresql"
        assert db_mod.engine.dialect.driver == "psycopg2"
        assert db_mod.connect_args == {}
        db_mod.engine.dispose()

        # 3. Unset DATABASE_URL -> SQLite fallback preserved
        monkeypatch.delenv("DATABASE_URL", raising=False)
        importlib.reload(db_mod)
        assert db_mod.Base is original_base
        assert db_mod.DATABASE_URL.startswith("sqlite:///")
        assert db_mod.engine.dialect.name == "sqlite"
        assert db_mod.connect_args == {"check_same_thread": False, "timeout": 30}
        db_mod.engine.dispose()
    finally:
        monkeypatch.delenv("DATABASE_URL", raising=False)
        importlib.reload(db_mod)
