
import pytest

from fastapi.testclient import TestClient
from unittest.mock import Mock

from evalarena.api.main import app

from evalarena.api.dependencies import (
    get_llm_service,
)

from evalarena.api.schemas.llm import (
    GenerationResponse,
)

from evalarena.api.services.llm_service import (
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



from unittest.mock import patch

from evalarena.api.services.llm_service import (
    LLMService,
)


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
