# Tests whether the multi-agent API works correctly and rejects invalid requests.

import pytest

from fastapi.testclient import TestClient

from evalarena.api.main import app


client = TestClient(app)

ENDPOINT = "/api/v1/agents/run"


@pytest.fixture(scope="module")
def agent_result():

    response = client.post(
        ENDPOINT,
        json={
            "session": "test-agent",
            "dataset": "Iris",
            "engine": "python",
        },
    )

    assert response.status_code == 200

    return response.json()


def test_agent_api_success(agent_result):

    assert agent_result["execution"]["status"] == "completed"


def test_all_tasks_succeeded(agent_result):

    results = agent_result["execution"]["results"]

    assert len(results) == 6

    assert all(
        task["status"] == "succeeded"
        for task in results.values()
    )


def test_reviewer_accepted(agent_result):

    assert agent_result["review"]["accepted"] is True

    assert agent_result["review"]["findings"] == []


def test_agent_messages(agent_result):

    messages = agent_result["messages"]

    assert len(messages) >= 14

    assert messages[0]["sender"] == "manager"

    assert messages[-1]["sender"] == "reviewer"


def test_model_measurement(agent_result):

    metrics = agent_result["execution"]["results"]["measure"]["value"]

    assert 0 <= metrics["training_accuracy"] <= 1

    assert 0 <= metrics["testing_accuracy"] <= 1

    assert metrics["inference_latency_ms"] >= 0

    assert metrics["training_seconds"] >= 0

    assert metrics["provenance"] == "measured_local"


def test_overfitting_assessment(agent_result):

    results = agent_result["execution"]["results"]

    metrics = results["measure"]["value"]

    gap = results["gap"]["value"]

    assert gap["accuracy_gap"] == pytest.approx(
        metrics["training_accuracy"]
        - metrics["testing_accuracy"]
    )


def test_security_audit(agent_result):

    audit = agent_result["execution"]["results"]["audit"]["value"]

    assert audit["argument_validation_passed"] is True


def test_hallucination_not_applicable(agent_result):

    result = agent_result["execution"]["results"]["hallucination"]["value"]

    assert result["status"] == "not_applicable"


def test_invalid_engine():

    response = client.post(
        ENDPOINT,
        json={
            "session": "test",
            "engine": "invalid",
        },
    )

    assert response.status_code == 422


def test_invalid_dataset():

    response = client.post(
        ENDPOINT,
        json={
            "session": "test",
            "dataset": "unknown",
        },
    )

    assert response.status_code == 422


def test_missing_session():

    response = client.post(ENDPOINT, json={})

    assert response.status_code == 422


def test_empty_session():

    response = client.post(
        ENDPOINT,
        json={"session": ""},
    )

    assert response.status_code == 422


def test_unknown_argument():

    response = client.post(
        ENDPOINT,
        json={
            "session": "test",
            "unknown_field": True,
        },
    )

    assert response.status_code == 422


def test_langgraph_engine():

    response = client.post(
        ENDPOINT,
        json={
            "session": "test-langgraph",
            "dataset": "Iris",
            "engine": "langgraph",
        },
    )

    assert response.status_code == 200

    result = response.json()

    assert result["execution"]["status"] == "completed"

    assert result["review"]["accepted"] is True