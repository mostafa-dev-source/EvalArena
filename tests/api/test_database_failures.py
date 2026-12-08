# Ensures database exceptions are translated to safe responses without leaking diagnostics.

from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from evalarena.api.dependencies import get_db
from evalarena.api.main import app


def test_database_outage_returns_503_without_exposing_internal_details():
    def unavailable():
        raise OperationalError("private diagnostic", {}, RuntimeError())

    app.dependency_overrides[get_db] = unavailable
    try:
        with TestClient(app) as client:
            response = client.get("/api/v1/experiments")
        assert response.status_code == 503
        assert response.json() == {"detail": "Database unavailable"}
    finally:
        app.dependency_overrides.pop(get_db, None)
