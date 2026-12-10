
from fastapi.testclient import TestClient

from evalarena.api.main import app


# Test the API without starting a real HTTP server.
client = TestClient(app)


def test_root():

    response = client.get("/")

    assert response.status_code == 200

    data = response.json()

    assert data["name"] == "EvalArena"
    assert data["version"] == "0.1.0"


def test_health_check():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_unknown_endpoint():

    response = client.get("/unknown")

    assert response.status_code == 404


def test_invalid_http_method():

    response = client.post("/health")

    assert response.status_code == 405


def test_openapi_documentation():

    response = client.get("/openapi.json")

    assert response.status_code == 200

    assert "/health" in response.json()["paths"]


def test_response_content_type():

    response = client.get("/health")

    assert "application/json" in (
        response.headers["content-type"]
    )


def test_evaluate_classification():
    response = client.post("/api/v1/evaluate", json={
        "model_name": "ExampleClassifier",
        "y_true": [0, 0, 1, 1],
        "y_pred": [0, 1, 0, 1],
    })

    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == "ExampleClassifier"
    assert data["total_samples"] == 4
    assert data["accuracy"] == data["precision"] == data["recall"] == data["f1_score"] == 0.5
    assert data["latency_ms"] >= 0


def test_evaluate_rejects_unequal_label_counts():
    response = client.post("/api/v1/evaluate", json={
        "model_name": "ExampleClassifier",
        "y_true": [0, 1],
        "y_pred": [0],
    })

    assert response.status_code == 422
