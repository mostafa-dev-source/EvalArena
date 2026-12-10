
import pytest

from unittest.mock import Mock
from fastapi.testclient import TestClient

from evalarena.api.main import app

from evalarena.api.dependencies import (
    get_rag_service,
)

from evalarena.api.services.rag_service import (
    RAGService,
    KnowledgeBaseEmptyError,
)


@pytest.fixture
def pipeline():

    pipeline = Mock()

    pipeline.retriever.is_indexed.return_value = True

    pipeline.retriever.get_collection_info.return_value = {
        "collection": "evalarena_documents",
        "total_chunks": 10,
        "embedding_model": "test-encoder",
        "distance_metric": "cosine",
    }

    pipeline.ask.return_value = {
        "question": "What is EvalArena?",
        "answer": "An AI testing laboratory.",
        "status": "Generated",
        "sources": [
            {
                "reference": "Source 1",
                "id": "chunk-1",
                "source": "evalarena.txt",
                "score": 0.95,
            }
        ],
        "retrieved_chunks": [],
        "retrieval_time": 0.01,
        "generation_time": 0.5,
        "total_time": 0.51,
    }

    pipeline.ingest.return_value = {
        "total_documents": 3,
        "total_chunks": 10,
        "embedding_dimension": 384,
    }

    return pipeline


@pytest.fixture
def client(pipeline):

    service = RAGService(pipeline=pipeline)

    app.dependency_overrides[get_rag_service] = (
        lambda: service
    )

    try:
        with TestClient(app) as client:
            yield client

    finally:
        app.dependency_overrides.pop(
            get_rag_service,
            None,
        )


def test_rag_info(client):

    response = client.get("/api/v1/rag/info")

    assert response.status_code == 200
    assert response.json()["total_chunks"] == 10


def test_rag_query(client, pipeline):

    response = client.post(
        "/api/v1/rag/query",
        json={"question": "What is EvalArena?"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["answer"]
    assert data["status"] == "Generated"
    assert len(data["sources"]) == 1

    pipeline.ask.assert_called_once_with(
        question="What is EvalArena?",
        top_k=3,
        min_score=0.3,
    )


def test_rag_index(client, pipeline):

    response = client.post(
        "/api/v1/rag/index",
        json={},
    )

    assert response.status_code == 200
    assert response.json()["total_documents"] == 3

    pipeline.ingest.assert_called_once()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"question": ""},
        {"question": "   "},
        {"question": 123},
        {"question": "Hello", "top_k": 0},
        {"question": "Hello", "top_k": 11},
        {"question": "Hello", "min_score": 2},
        {"question": "Hello", "unexpected": True},
    ],
)
def test_invalid_query(client, pipeline, payload):

    response = client.post(
        "/api/v1/rag/query",
        json=payload,
    )

    assert response.status_code == 422

    pipeline.ask.assert_not_called()


def test_empty_knowledge_base(client, pipeline):

    pipeline.retriever.is_indexed.return_value = False

    response = client.post(
        "/api/v1/rag/query",
        json={"question": "Hello"},
    )

    assert response.status_code == 409

    pipeline.ask.assert_not_called()


def test_no_evidence(client, pipeline):

    pipeline.ask.return_value.update({
        "status": "No Evidence",
        "answer": "Not enough information.",
        "sources": [],
        "generation_time": 0.0,
    })

    response = client.post(
        "/api/v1/rag/query",
        json={"question": "Unknown topic"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "No Evidence"
    assert response.json()["sources"] == []


def test_ollama_failure(client, pipeline):

    pipeline.ask.side_effect = RuntimeError(
        "Private internal connection details"
    )

    response = client.post(
        "/api/v1/rag/query",
        json={"question": "Hello"},
    )

    assert response.status_code == 503

    assert "Private internal" not in response.text


def test_invalid_overlap(client, pipeline):

    response = client.post(
        "/api/v1/rag/index",
        json={
            "chunk_size": 50,
            "overlap": 50,
        },
    )

    assert response.status_code == 422

    pipeline.ingest.assert_not_called()


def test_arbitrary_directory_rejected(client, pipeline):

    response = client.post(
        "/api/v1/rag/index",
        json={"directory": "../"},
    )

    assert response.status_code == 422

    pipeline.ingest.assert_not_called()
