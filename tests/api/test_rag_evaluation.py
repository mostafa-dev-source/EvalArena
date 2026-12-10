
import pytest

from unittest.mock import Mock
from fastapi.testclient import TestClient

from evalarena.api.main import app

from evalarena.api.dependencies import (
    get_rag_evaluation_service,
)

from evalarena.api.services.rag_evaluation_service import (
    RAGEvaluationService,
)


PAYLOAD = {
    "question": "What is EvalArena?",
    "prediction": "An AI laboratory.",
    "reference": "An AI laboratory.",
    "context": "EvalArena is an AI laboratory.",
}


@pytest.fixture
def judge():

    return Mock(
        return_value=(
            '{"correctness": 1.0, '
            '"faithfulness": 1.0, '
            '"relevance": 1.0}'
        )
    )


@pytest.fixture
def client(judge):

    service = RAGEvaluationService(
        judge=judge
    )

    app.dependency_overrides[
        get_rag_evaluation_service
    ] = lambda: service

    try:

        with TestClient(app) as client:
            yield client

    finally:

        app.dependency_overrides.pop(
            get_rag_evaluation_service,
            None,
        )


def test_successful_evaluation(client, judge):

    response = client.post(
        "/api/v1/rag/evaluate",
        json=PAYLOAD,
    )

    assert response.status_code == 200

    data = response.json()

    assert data["exact_match"] == 1.0
    assert data["token_f1"] == 1.0
    assert data["correctness"] == 1.0
    assert data["faithfulness"] == 1.0
    assert data["relevance"] == 1.0

    judge.assert_called_once()


def test_different_answers(client):

    payload = {
        **PAYLOAD,
        "prediction": "A restaurant.",
    }

    response = client.post(
        "/api/v1/rag/evaluate",
        json=payload,
    )

    assert response.status_code == 200
    assert response.json()["exact_match"] == 0
    assert response.json()["token_f1"] == 0


@pytest.mark.parametrize(
    "field",
    [
        "question",
        "prediction",
        "reference",
        "context",
    ],
)
def test_empty_fields(client, judge, field):

    payload = {
        **PAYLOAD,
        field: "   ",
    }

    response = client.post(
        "/api/v1/rag/evaluate",
        json=payload,
    )

    assert response.status_code == 422

    judge.assert_not_called()


def test_missing_reference(client, judge):

    payload = PAYLOAD.copy()
    payload.pop("reference")

    response = client.post(
        "/api/v1/rag/evaluate",
        json=payload,
    )

    assert response.status_code == 422

    judge.assert_not_called()


def test_invalid_judge_json(client, judge):

    judge.return_value = "Invalid JSON"

    response = client.post(
        "/api/v1/rag/evaluate",
        json=PAYLOAD,
    )

    assert response.status_code == 502


def test_invalid_judge_score(client, judge):

    judge.return_value = (
        '{"correctness": 5, '
        '"faithfulness": 1, '
        '"relevance": 1}'
    )

    response = client.post(
        "/api/v1/rag/evaluate",
        json=PAYLOAD,
    )

    assert response.status_code == 502


def test_judge_unavailable(client, judge):

    judge.side_effect = RuntimeError(
        "Private connection details"
    )

    response = client.post(
        "/api/v1/rag/evaluate",
        json=PAYLOAD,
    )

    assert response.status_code == 503

    assert "Private connection" not in response.text


def test_evaluation_latency(client):

    response = client.post(
        "/api/v1/rag/evaluate",
        json=PAYLOAD,
    )

    assert response.status_code == 200

    assert response.json()[
        "evaluation_latency_ms"
    ] >= 0


def test_extra_field_rejected(client, judge):

    response = client.post(
        "/api/v1/rag/evaluate",
        json={
            **PAYLOAD,
            "judge_model": "unknown-model",
        },
    )

    assert response.status_code == 422

    judge.assert_not_called()
