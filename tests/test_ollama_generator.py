import json
from unittest.mock import Mock, patch

import pytest

from evalarena.llm.ollama_admission import OllamaCapacityError, ollama_generation_slot
from evalarena.rag.generator import OllamaGenerator


class Response:
    def __init__(self, value):
        self.content = json.dumps(value).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size):
        yield self.content


@pytest.fixture
def tags():
    return {
        "models": [
            {
                "name": "qwen2.5:1.5b",
                "size": 42,
                "details": {"parameter_size": "1.5B"},
                "capabilities": ["completion", "tools"],
            },
            {
                "name": "embeddinggemma:latest",
                "size": 42,
                "details": {"parameter_size": "300M"},
                "capabilities": ["embedding"],
            },
        ]
    }


def test_model_discovery_excludes_embedding_only_models(tags):
    with patch("evalarena.rag.generator.requests.get", return_value=Response(tags)):
        models = OllamaGenerator().list_models()

    assert [model["name"] for model in models] == ["qwen2.5:1.5b"]
    assert models[0]["parameter_size"] == "1.5B"


def test_metadata_stream_rejects_oversize_before_parsing():
    with patch("evalarena.rag.generator.requests.get", return_value=Response("x" * 65536)) as get:
        with pytest.raises(RuntimeError, match="too large"):
            OllamaGenerator().list_models()
    assert get.call_args.kwargs["stream"] is True


def test_catalog_uses_one_deadline_across_model_lookups():
    tags = {"models": [{"name": "test"}]}
    with patch("evalarena.rag.generator.requests.get", return_value=Response(tags)), \
            patch("evalarena.rag.generator.requests.post") as post, \
            patch("evalarena.rag.generator.monotonic", side_effect=[0, 0, 1, 2, 6]):
        with pytest.raises(TimeoutError):
            OllamaGenerator().list_models()
    post.assert_not_called()


def test_generation_uses_installed_model_and_actual_ollama_metrics(tags):
    result = {
        "response": "Ready.",
        "done": True,
        "prompt_eval_count": 4,
        "eval_count": 2,
        "total_duration": 2_500_000_000,
        "eval_duration": 500_000_000,
    }
    post = Mock(return_value=Response(result))
    with patch("evalarena.rag.generator.requests.get", return_value=Response(tags)):
        with patch("evalarena.rag.generator.requests.post", post):
            generated = OllamaGenerator().generate_completion(
                "Write one sentence.",
                model_name="qwen2.5:1.5b",
                strategy="top_k",
                temperature=0.7,
                top_k=20,
                max_new_tokens=12,
                seed=17,
            )

    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "qwen2.5:1.5b"
    assert payload["options"] == {
        "num_predict": 12,
        "num_ctx": 4096,
        "temperature": 0.7,
        "top_k": 20,
        "seed": 17,
    }
    assert generated == {
        "generated_text": "Ready.",
        "input_tokens": 4,
        "generated_tokens": 2,
        "total_tokens": 6,
        "generation_time": 2.5,
        "tokens_per_second": 4.0,
    }


def test_missing_usage_counters_remain_unavailable(tags):
    with patch("evalarena.rag.generator.requests.get", return_value=Response(tags)):
        with patch(
            "evalarena.rag.generator.requests.post",
            return_value=Response({"response": "Ready.", "done": True}),
        ):
            generated = OllamaGenerator().generate_completion(
                "Write one sentence.",
                model_name="qwen2.5:1.5b",
            )

    assert generated["input_tokens"] is None
    assert generated["generated_tokens"] is None
    assert generated["total_tokens"] is None
    assert generated["tokens_per_second"] is None
    assert generated["generation_time"] > 0


def test_uninstalled_model_is_never_sent_to_ollama(tags):
    post = Mock()
    with patch("evalarena.rag.generator.requests.get", return_value=Response(tags)):
        with patch("evalarena.rag.generator.requests.post", post):
            with pytest.raises(ValueError, match="not approved"):
                OllamaGenerator().generate_completion(
                    "Hello",
                    model_name="not-installed",
                )

    post.assert_not_called()


def test_missing_capabilities_are_discovered_from_model_show(tags):
    tags["models"][0].pop("capabilities")
    post = Mock(return_value=Response({"capabilities": ["completion"]}))
    with patch("evalarena.rag.generator.requests.get", return_value=Response(tags)):
        with patch("evalarena.rag.generator.requests.post", post):
            models = OllamaGenerator().list_models()

    assert [model["name"] for model in models] == ["qwen2.5:1.5b"]
    assert post.call_args.args[0].endswith("/api/show")


def test_model_admission_is_bounded_and_released():
    with ollama_generation_slot():
        with pytest.raises(OllamaCapacityError):
            with ollama_generation_slot(timeout=0.01):
                pass

    with ollama_generation_slot(timeout=0.01):
        pass
