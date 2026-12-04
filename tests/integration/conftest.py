"""Integration tests run against a real Postgres: a separate `<db>_test` database, migrated with
the real Alembic migration (so the migration itself is under test).

If Postgres is not reachable the tests are skipped with a reason, unless REQUIRE_DB=1 is set
(CI sets it), in which case they fail. A missing database can never silently pass in CI.
"""

import os
from collections.abc import Iterator

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import make_session_factory


def _test_database_url() -> str:
    url = make_url(get_settings().database_url)
    return url.set(database=f"{url.database}_test").render_as_string(hide_password=False)


def _ensure_database_exists(test_url: str) -> None:
    url = make_url(test_url)
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    try:
        with admin.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": url.database}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    finally:
        admin.dispose()


@pytest.fixture(scope="session")
def engine() -> Iterator[Engine]:
    test_url = _test_database_url()
    try:
        _ensure_database_exists(test_url)
    except OperationalError as exc:
        reason = f"Postgres not reachable ({exc.__class__.__name__}); start it with tasks.py up"
        if os.environ.get("REQUIRE_DB") == "1":
            pytest.fail(reason)
        pytest.skip(reason)

    config = Config("alembic.ini")
    config.set_main_option("sqlalchemy.url", test_url.replace("%", "%%"))
    config.attributes["configure_logger"] = False
    command.upgrade(config, "head")

    eng = create_engine(test_url)
    yield eng
    eng.dispose()


@pytest.fixture
def session(engine: Engine) -> Iterator[Session]:
    """A session whose work is rolled back after each test."""
    connection = engine.connect()
    transaction = connection.begin()
    sess = make_session_factory(engine)(bind=connection, join_transaction_mode="create_savepoint")
    try:
        yield sess
    finally:
        sess.close()
        transaction.rollback()
        connection.close()
