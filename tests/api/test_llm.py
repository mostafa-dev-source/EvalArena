
import os
from unittest.mock import Mock, patch

import pytest
from fastapi.testclient import TestClient

from evalarena.api.dependencies import (
    get_llm_service,
)
from evalarena.api.main import app
from evalarena.api.schemas.llm import (
    GenerationResponse,
    ModelCatalogResponse,
    OllamaGenerationResponse,
)
from evalarena.api.services.llm_service import (
    LLMService,
    ModelUnavailableError,
)


@pytest.fixture
def service():

    mock = Mock()

    mock.get_info.return_value = {
        "model_name": "EvalArena-GPT2",
        "device": "cpu",
    }

    mock.generate.return_value = GenerationResponse(
        model_name="EvalArena-GPT2",
        prompt="EvalArena is",
        strategy="greedy",
        full_text="EvalArena is an AI laboratory.",
        generated_text=" an AI laboratory.",
        input_tokens=4,
        generated_tokens=4,
        total_tokens=8,
        generation_time=0.5,
        tokens_per_second=8.0,
    )
    mock.list_models.return_value = ModelCatalogResponse(models=[
        {"id": "qwen2.5:1.5b", "name": "qwen2.5:1.5b", "provider": "ollama"},
    ])
    mock.generate_ollama.return_value = OllamaGenerationResponse(
        model_name="qwen2.5:1.5b",
        prompt="Write one sentence.",
        strategy="greedy",
        full_text="Write one sentence.Ready.",
        generated_text="Ready.",
        input_tokens=4,
        generated_tokens=2,
        total_tokens=6,
        generation_time=0.25,
        tokens_per_second=8.0,
    )

    return mock


@pytest.fixture
def client(service):

    # Replace the real service during testing.
    app.dependency_overrides[get_llm_service] = (
        lambda: service
    )

    try:
        with TestClient(app) as test_client:
            yield test_client

    finally:
        app.dependency_overrides.pop(
            get_llm_service,
            None,
        )


def test_model_info(client, service):

    response = client.get("/api/v1/llm/info")

    assert response.status_code == 200

    assert response.json()["model_name"] == (
        "EvalArena-GPT2"
    )

    service.get_info.assert_called_once()


def test_available_models(client, service):
    response = client.get("/api/v1/llm/models")

    assert response.status_code == 200
    assert response.json()["models"] == [
        {
            "id": "qwen2.5:1.5b",
            "name": "qwen2.5:1.5b",
            "provider": "ollama",
            "parameter_size": None,
            "size_bytes": None,
        }
    ]
    service.list_models.assert_called_once()


def test_model_catalog_includes_only_usable_local_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").touch()
    ollama = Mock()
    ollama.list_models.return_value = [
        {"name": "qwen2.5:1.5b", "parameter_size": "1.5B", "size_bytes": 100}
    ]
    service = LLMService(model_path=tmp_path, ollama_generator=ollama)

    catalog = service.list_models()

    assert [model.id for model in catalog.models] == ["evalarena-gpt2", "qwen2.5:1.5b"]
    assert catalog.models[0].provider == "local"
    assert catalog.models[1].provider == "ollama"


@pytest.mark.parametrize("error", [RuntimeError("bad metadata"), TimeoutError("offline")])
def test_offline_ollama_preserves_local_catalog_and_recovers(tmp_path, error):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").touch()
    ollama = Mock()
    ollama.list_models.side_effect = [error, [{"name": "qwen2.5:1.5b"}]]
    service = LLMService(model_path=tmp_path, ollama_generator=ollama)
    assert [m.id for m in service.list_models().models] == ["evalarena-gpt2"]
    assert [m.provider for m in service.list_models().models] == ["local", "ollama"]


def test_unmounted_checkpoint_does_not_mask_ollama_failure(tmp_path):
    ollama = Mock()
    ollama.list_models.side_effect = [TimeoutError(), [{"name": "qwen2.5:1.5b"}]]
    service = LLMService(model_path=tmp_path, ollama_generator=ollama)
    with pytest.raises(TimeoutError):
        service.list_models()
    assert [m.provider for m in service.list_models().models] == ["ollama"]


def test_generate_with_approved_ollama_model(client, service):
    response = client.post(
        "/api/v1/llm/ollama/generate",
        json={
            "model_name": "qwen2.5:1.5b",
            "prompt": "Write one sentence.",
            "strategy": "top_k",
            "temperature": 0.7,
            "top_k": 20,
            "max_new_tokens": 12,
            "seed": 17,
        },
    )

    assert response.status_code == 200
    data = response.json()
    assert data["model_name"] == "qwen2.5:1.5b"
    assert data["generated_text"] == "Ready."
    assert data["input_tokens"] == 4
    assert data["generated_tokens"] == 2
    assert data["tokens_per_second"] == 8.0
    request = service.generate_ollama.call_args.args[0]
    assert request.model_name == "qwen2.5:1.5b"
    assert request.strategy == "top_k"
    assert request.top_k == 20


def test_invalid_ollama_generation_is_rejected(client, service):
    response = client.post(
        "/api/v1/llm/ollama/generate",
        json={
            "model_name": "qwen2.5:1.5b",
            "prompt": "Write one sentence.",
            "max_new_tokens": 257,
            "base_url": "http://unapproved.example",
        },
    )

    assert response.status_code == 422
    service.generate_ollama.assert_not_called()


def test_generate_text(client, service):

    response = client.post(
        "/api/v1/llm/generate",
        json={
            "prompt": "EvalArena is",
            "max_new_tokens": 20,
        },
    )

    assert response.status_code == 200

    data = response.json()

    assert data["generated_text"]
    assert data["model_name"] == "EvalArena-GPT2"

    service.generate.assert_called_once()

    request = service.generate.call_args.args[0]

    assert request.prompt == "EvalArena is"
    assert request.max_new_tokens == 20


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"prompt": ""},
        {"prompt": "   "},
        {"prompt": 123},
        {"prompt": "Hello", "max_new_tokens": 0},
        {"prompt": "Hello", "max_new_tokens": 257},
        {"prompt": "Hello", "strategy": "invalid"},
        {"prompt": "Hello", "temperature": 0},
        {"prompt": "Hello", "top_k": 0},
        {"prompt": "Hello", "top_p": 1.5},
        {"prompt": "Hello", "seed": -1},
        {"prompt": "Hello", "unexpected": True},
    ],
)
def test_invalid_request(client, service, payload):

    response = client.post(
        "/api/v1/llm/generate",
        json=payload,
    )

    assert response.status_code == 422

    # Invalid input must never reach the model.
    service.generate.assert_not_called()


def test_model_unavailable(client, service):

    service.generate.side_effect = (
        ModelUnavailableError("Private model path")
    )

    response = client.post(
        "/api/v1/llm/generate",
        json={"prompt": "Hello"},
    )

    assert response.status_code == 503

    assert "Private model path" not in response.text


def test_model_info_unavailable(client, service):

    service.get_info.side_effect = (
        ModelUnavailableError("Unavailable")
    )

    response = client.get("/api/v1/llm/info")

    assert response.status_code == 503


def test_context_length_error(client, service):

    service.generate.side_effect = ValueError(
        "Generation exceeds model context length."
    )

    response = client.post(
        "/api/v1/llm/generate",
        json={"prompt": "Hello"},
    )

    assert response.status_code == 422


def test_generation_metrics(client):

    response = client.post(
        "/api/v1/llm/generate",
        json={"prompt": "EvalArena is"},
    )

    assert response.status_code == 200

    data = response.json()

    assert data["generation_time"] >= 0
    assert data["tokens_per_second"] >= 0

    assert data["total_tokens"] == (
        data["input_tokens"]
        + data["generated_tokens"]
    )


def test_invalid_http_method(client):

    response = client.get(
        "/api/v1/llm/generate"
    )

    assert response.status_code == 405


def test_lazy_loading(tmp_path):

    service = LLMService(model_path=tmp_path)

    assert service.model is None
    assert service.generator is None


def test_model_loaded_only_once(tmp_path):

    module = "evalarena.api.services.llm_service"

    with patch(
        f"{module}.PretrainedLanguageModel"
    ) as loader:

        with patch(
            f"{module}.TextGenerator"
        ) as generator:

            model = loader.return_value

            model.get_model_info.return_value = {
                "device": "cpu",
            }

            service = LLMService(
                model_path=tmp_path
            )

            service.get_info()
            service.get_info()
            service.get_info()

            loader.assert_called_once()
            model.load.assert_called_once()
            generator.assert_called_once()


def test_missing_checkpoint(tmp_path):

    service = LLMService(
        model_path=tmp_path / "missing"
    )

    with pytest.raises(ModelUnavailableError):
        service.get_info()


@pytest.mark.ollama
@pytest.mark.skipif(os.getenv("EVALARENA_LIVE_TESTS") != "1", reason="Opt-in local model validation")
def test_live_ollama_model_endpoints():
    service = LLMService()
    previous = app.dependency_overrides.get(get_llm_service)
    app.dependency_overrides[get_llm_service] = lambda: service
    try:
        with TestClient(app) as client:
            catalog = client.get("/api/v1/llm/models")
            assert catalog.status_code == 200
            models = catalog.json()["models"]
            names = [model["name"] for model in models]
            assert "embeddinggemma:latest" not in names
            model_name = next(model["id"] for model in models if model["provider"] == "ollama")
            response = client.post(
                "/api/v1/llm/ollama/generate",
                json={
                    "model_name": model_name,
                    "prompt": "Reply with exactly READY.",
                    "strategy": "greedy",
                    "max_new_tokens": 8,
                },
            )
        assert response.status_code == 200
        result = response.json()
        assert result["generated_text"].strip()
        assert result["generation_time"] > 0
        assert result["generated_tokens"] > 0
        assert result["total_tokens"] == result["input_tokens"] + result["generated_tokens"]
    finally:
        if previous is None:
            app.dependency_overrides.pop(get_llm_service, None)
        else:
            app.dependency_overrides[get_llm_service] = previous
