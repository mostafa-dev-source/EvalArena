# Signs authenticated admin requests for pre-existing API contract tests.

import os
from secrets import token_hex
from uuid import uuid4

import pytest
from starlette.testclient import TestClient

from evalarena.api import access, security
from evalarena.api.security_context import Principal

LEGACY_API_FILES = {
    "test_main.py", "test_agent_api.py", "test_database_failures.py",
    "test_neural_training.py", "test_llm.py", "test_rag.py", "test_rag_evaluation.py",
    "test_postgresql_workflows.py",
}


@pytest.fixture(autouse=True, scope="module")
def authenticated_legacy_contracts(request):
    if request.node.path.name not in LEGACY_API_FILES:
        yield
        return
    user_id, family = uuid4(), uuid4()
    if request.node.path.name == "test_postgresql_workflows.py" and os.getenv("EVALARENA_POSTGRES_TESTS") == "1":
        from evalarena.database.config import get_database_settings

        database = get_database_settings()
        if (database.db_host in {"127.0.0.1", "localhost", "::1"}
                and database.db_name.startswith("evalarena_") and database.db_name.endswith("_test")):
            user_id = security.create_user(f"{user_id.hex}@evalarena.test", token_hex(32), "admin").id
    token_hex_key = token_hex(32)
    send = TestClient.request

    with pytest.MonkeyPatch.context() as monkeypatch:
        monkeypatch.setattr(security, "signing_key", lambda: token_hex_key)
        access_token = security.issue_access(user_id, family)
        monkeypatch.setattr(security, "session_identity", lambda user, session: (
            Principal(user_id, "admin") if user == user_id and session == family else None
        ))
        monkeypatch.setattr(access, "rate_allowed", lambda *_: True)

        def authenticated_request(client, method, url, **kwargs):
            headers = dict(kwargs.pop("headers", {}) or {})
            headers.setdefault("Authorization", f"Bearer {access_token}")
            return send(client, method, url, headers=headers, **kwargs)

        monkeypatch.setattr(TestClient, "request", authenticated_request)
        yield
