
import pytest
import torch

from unittest.mock import MagicMock, patch
from transformers import GPT2Config, GPT2LMHeadModel

from evalarena.llm.pretrained_model import (
    PretrainedLanguageModel,
)


# Create a tiny model for testing.
@pytest.fixture
def tiny_model():

    torch.manual_seed(42)

    config = GPT2Config(
        vocab_size=20,
        n_positions=32,
        n_embd=16,
        n_layer=2,
        n_head=4,
        bos_token_id=1,
        eos_token_id=1,
    )

    return GPT2LMHeadModel(config)


# Create a simulated tokenizer.
@pytest.fixture
def tokenizer():

    tokenizer = MagicMock()

    tokenizer.return_value = {
        "input_ids": torch.tensor([[2, 3, 4]])
    }

    tokenizer.decode.side_effect = (
        lambda ids, **kwargs: f"token_{ids[0]}"
    )

    return tokenizer


# Load the tiny model without downloading anything.
@pytest.fixture
def loaded_model(tiny_model, tokenizer):

    with patch(
        "evalarena.llm.pretrained_model."
        "AutoTokenizer.from_pretrained",
        return_value=tokenizer,
    ), patch(
        "evalarena.llm.pretrained_model."
        "AutoModelForCausalLM.from_pretrained",
        return_value=tiny_model,
    ):

        model = PretrainedLanguageModel()

        model.load()

        return model


# Check model creation.
def test_model_creation():

    model = PretrainedLanguageModel()

    assert isinstance(
        model,
        PretrainedLanguageModel,
    )


# Check the default model name.
def test_default_model_name():

    model = PretrainedLanguageModel()

    assert model.model_name == "distilbert/distilgpt2"


# Check the default device.
def test_default_device():

    model = PretrainedLanguageModel()

    assert str(model.device) == "cpu"


# Check the initial loading state.
def test_initial_state():

    model = PretrainedLanguageModel()

    assert not model.is_loaded()
    assert model.model is None
    assert model.tokenizer is None


# Check successful loading.
def test_model_loaded(loaded_model):

    assert loaded_model.is_loaded()


# Check evaluation mode.
def test_evaluation_mode(loaded_model):

    assert not loaded_model.model.training


# Check that load returns the wrapper.
def test_load_returns_self(tiny_model, tokenizer):

    model = PretrainedLanguageModel()

    with patch(
        "evalarena.llm.pretrained_model."
        "AutoTokenizer.from_pretrained",
        return_value=tokenizer,
    ), patch(
        "evalarena.llm.pretrained_model."
        "AutoModelForCausalLM.from_pretrained",
        return_value=tiny_model,
    ):

        assert model.load() is model


# Check token encoding.
def test_encode(loaded_model):

    tokens = loaded_model.encode("I love AI")

    assert tokens.shape == (1, 3)
    assert tokens.dtype == torch.long


# Check token decoding.
def test_decode(loaded_model):

    result = loaded_model.decode([2])

    assert result == "token_2"


# Check the number of predictions.
def test_prediction_count(loaded_model):

    predictions = loaded_model.predict_next_token(
        "I love",
        top_k=5,
    )

    assert len(predictions) == 5


# Check prediction structure.
def test_prediction_structure(loaded_model):

    predictions = loaded_model.predict_next_token(
        "I love"
    )

    for prediction in predictions:

        assert "token_id" in prediction
        assert "token" in prediction
        assert "probability" in prediction


# Check probability ranges.
def test_probability_range(loaded_model):

    predictions = loaded_model.predict_next_token(
        "I love"
    )

    for prediction in predictions:

        assert 0 <= prediction["probability"] <= 1


# Check prediction ordering.
def test_prediction_order(loaded_model):

    predictions = loaded_model.predict_next_token(
        "I love"
    )

    probabilities = [
        prediction["probability"]
        for prediction in predictions
    ]

    assert probabilities == sorted(
        probabilities,
        reverse=True,
    )


# Check that all probabilities sum to one.
def test_probability_sum(loaded_model):

    predictions = loaded_model.predict_next_token(
        "I love",
        top_k=20,
    )

    total = sum(
        prediction["probability"]
        for prediction in predictions
    )

    assert total == pytest.approx(
        1.0,
        abs=1e-6,
    )


# Check requests larger than the vocabulary.
def test_large_top_k(loaded_model):

    predictions = loaded_model.predict_next_token(
        "I love",
        top_k=100,
    )

    assert len(predictions) == 20


# Check the parameter count.
def test_parameter_count(loaded_model):

    expected = sum(
        parameter.numel()
        for parameter in loaded_model.model.parameters()
    )

    assert loaded_model.count_parameters() == expected
    assert expected > 0


# Check model architecture information.
def test_model_info(loaded_model):

    info = loaded_model.get_model_info()

    assert info["model_type"] == "gpt2"
    assert info["vocab_size"] == 20
    assert info["embedding_dim"] == 16
    assert info["num_layers"] == 2
    assert info["num_heads"] == 4
    assert info["max_sequence_length"] == 32
    assert info["device"] == "cpu"


# Check parameter memory calculation.
def test_memory_calculation(loaded_model):

    expected = sum(
        parameter.numel() * parameter.element_size()
        for parameter in loaded_model.model.parameters()
    ) / (1024 ** 2)

    info = loaded_model.get_model_info()

    assert info["parameter_memory_mb"] == pytest.approx(
        expected
    )


# Check invalid model names.
@pytest.mark.parametrize(
    "name",
    ["", " ", None, 123],
)
def test_invalid_model_name(name):

    with pytest.raises(ValueError):
        PretrainedLanguageModel(model_name=name)


# Check invalid text inputs.
@pytest.mark.parametrize(
    "text",
    ["", " ", None, 123],
)
def test_invalid_text(loaded_model, text):

    with pytest.raises(ValueError):
        loaded_model.encode(text)


# Check invalid top-k settings.
@pytest.mark.parametrize("top_k", [0, -1, 1.5])
def test_invalid_top_k(loaded_model, top_k):

    with pytest.raises(ValueError):

        loaded_model.predict_next_token(
            "Hello",
            top_k=top_k,
        )


# Check using a model before loading it.
@pytest.mark.parametrize(
    "method,args",
    [
        ("encode", ("Hello",)),
        ("decode", ([2],)),
        ("predict_next_token", ("Hello",)),
        ("count_parameters", ()),
        ("get_model_info", ()),
    ],
)
def test_unloaded_model(method, args):

    model = PretrainedLanguageModel()

    with pytest.raises(RuntimeError):

        getattr(model, method)(*args)


# Check inputs exceeding the context length.
def test_context_length(loaded_model):

    loaded_model.tokenizer.return_value = {
        "input_ids": torch.ones(
            1, 33, dtype=torch.long
        )
    }

    with pytest.raises(ValueError):

        loaded_model.predict_next_token("Hello")


# Check that predictions are reproducible.
def test_deterministic_predictions(loaded_model):

    first = loaded_model.predict_next_token("Hello")

    second = loaded_model.predict_next_token("Hello")

    assert first == second
