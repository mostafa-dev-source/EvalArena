# Prevents PostgreSQL integration tests from connecting to the live EvalArena database.

import os

import pytest
from sqlalchemy import text

from evalarena.database.config import get_database_settings
from evalarena.database.connection import session_scope


@pytest.fixture
def postgres_transaction():
    if os.getenv("EVALARENA_POSTGRES_TESTS") != "1":
        pytest.skip("Enable PostgreSQL tests against a dedicated local test database")
    settings = get_database_settings()
    if (settings.db_host not in {"127.0.0.1", "localhost", "::1"}
            or not settings.db_name.startswith("evalarena_") or not settings.db_name.endswith("_test")):
        pytest.fail("PostgreSQL tests require a local evalarena_*_test database")
    with session_scope() as session:
        actual = session.scalar(text("SELECT current_database()"))
        assert actual == settings.db_name
        assert session.scalar(text("SHOW server_version")).startswith("18.")
    return session_scope
