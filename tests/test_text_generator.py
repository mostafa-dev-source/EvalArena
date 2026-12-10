
import pytest
import torch

from unittest.mock import MagicMock, patch
from transformers import GPT2Config, GPT2LMHeadModel

from evalarena.llm.pretrained_model import PretrainedLanguageModel
from evalarena.llm.text_generator import TextGenerator


# Create a small local model.
@pytest.fixture
def pretrained_model():

    torch.manual_seed(42)

    config = GPT2Config(
        vocab_size=20,
        n_positions=32,
        n_embd=16,
        n_layer=1,
        n_head=4,
        bos_token_id=1,
        eos_token_id=1,
        pad_token_id=0,
    )

    model = GPT2LMHeadModel(config)

    # Create a simulated tokenizer.
    tokenizer = MagicMock()

    tokenizer.eos_token_id = 1
    tokenizer.pad_token_id = 0

    tokenizer.return_value = {
        "input_ids": torch.tensor([[2, 3, 4]])
    }

    tokenizer.decode.side_effect = (
        lambda ids, **kwargs:
        " ".join(str(token) for token in ids)
    )

    # Load without downloading files.
    wrapper = PretrainedLanguageModel()

    with patch(
        "evalarena.llm.pretrained_model."
        "AutoTokenizer.from_pretrained",
        return_value=tokenizer,
    ), patch(
        "evalarena.llm.pretrained_model."
        "AutoModelForCausalLM.from_pretrained",
        return_value=model,
    ):

        wrapper.load()

    return wrapper


# Create the text generator.
@pytest.fixture
def generator(pretrained_model):

    return TextGenerator(pretrained_model)


# Check generator creation.
def test_creation(generator):

    assert isinstance(generator, TextGenerator)


# Check unloaded model handling.
def test_unloaded_model():

    model = PretrainedLanguageModel()

    with pytest.raises(RuntimeError):
        TextGenerator(model)


# Check all generation strategies.
@pytest.mark.parametrize(
    "strategy",
    ["greedy", "temperature", "top_k", "top_p"],
)
def test_generation(generator, strategy):

    result = generator.generate(
        "I love AI",
        max_new_tokens=5,
        strategy=strategy,
        seed=42,
    )

    assert isinstance(result["full_text"], str)
    assert isinstance(result["generated_text"], str)
    assert result["strategy"] == strategy


# Check the result structure.
def test_result_structure(generator):

    result = generator.generate(
        "Hello",
        max_new_tokens=3,
    )

    expected_keys = {
        "prompt",
        "strategy",
        "full_text",
        "generated_text",
        "input_tokens",
        "generated_tokens",
        "total_tokens",
        "generation_time",
        "tokens_per_second",
    }

    assert expected_keys.issubset(result.keys())


# Check the input token count.
def test_input_tokens(generator):

    result = generator.generate(
        "Hello",
        max_new_tokens=3,
    )

    assert result["input_tokens"] == 3


# Check the generation length.
def test_max_new_tokens(generator):

    result = generator.generate(
        "Hello",
        max_new_tokens=5,
    )

    assert 1 <= result["generated_tokens"] <= 5


# Check total token count.
def test_total_tokens(generator):

    result = generator.generate(
        "Hello",
        max_new_tokens=5,
    )

    assert result["total_tokens"] == (
        result["input_tokens"]
        + result["generated_tokens"]
    )


# Check generation time.
def test_generation_time(generator):

    result = generator.generate(
        "Hello",
        max_new_tokens=3,
    )

    assert result["generation_time"] > 0


# Check generation speed.
def test_tokens_per_second(generator):

    result = generator.generate(
        "Hello",
        max_new_tokens=3,
    )

    expected = (
        result["generated_tokens"]
        / result["generation_time"]
    )

    assert result["tokens_per_second"] == pytest.approx(
        expected
    )


# Check deterministic greedy generation.
def test_greedy_deterministic(generator):

    first = generator.generate(
        "Hello",
        max_new_tokens=5,
    )

    second = generator.generate(
        "Hello",
        max_new_tokens=5,
    )

    assert first["full_text"] == second["full_text"]


# Check reproducible random sampling.
def test_seed_reproducibility(generator):

    first = generator.generate(
        "Hello",
        max_new_tokens=5,
        strategy="temperature",
        seed=42,
    )

    second = generator.generate(
        "Hello",
        max_new_tokens=5,
        strategy="temperature",
        seed=42,
    )

    assert first["full_text"] == second["full_text"]


# Check that the model uses evaluation mode.
def test_evaluation_mode(generator):

    generator.model.train()

    generator.generate(
        "Hello",
        max_new_tokens=3,
    )

    assert not generator.model.training


# Check greedy generation settings.
def test_greedy_settings(generator):

    with patch.object(
        generator.model,
        "generate",
        wraps=generator.model.generate,
    ) as mock_generate:

        generator.generate(
            "Hello",
            max_new_tokens=3,
            strategy="greedy",
        )

        settings = mock_generate.call_args.kwargs

        assert settings["do_sample"] is False
        assert settings["num_beams"] == 1


# Check temperature generation settings.
def test_temperature_settings(generator):

    with patch.object(
        generator.model,
        "generate",
        wraps=generator.model.generate,
    ) as mock_generate:

        generator.generate(
            "Hello",
            max_new_tokens=3,
            strategy="temperature",
            temperature=0.7,
        )

        settings = mock_generate.call_args.kwargs

        assert settings["do_sample"] is True
        assert settings["temperature"] == 0.7
        assert settings["top_k"] == 0
        assert settings["top_p"] == 1.0


# Check Top-K generation settings.
def test_top_k_settings(generator):

    with patch.object(
        generator.model,
        "generate",
        wraps=generator.model.generate,
    ) as mock_generate:

        generator.generate(
            "Hello",
            max_new_tokens=3,
            strategy="top_k",
            top_k=5,
        )

        settings = mock_generate.call_args.kwargs

        assert settings["top_k"] == 5
        assert settings["top_p"] == 1.0


# Check Top-P generation settings.
def test_top_p_settings(generator):

    with patch.object(
        generator.model,
        "generate",
        wraps=generator.model.generate,
    ) as mock_generate:

        generator.generate(
            "Hello",
            max_new_tokens=3,
            strategy="top_p",
            top_p=0.8,
        )

        settings = mock_generate.call_args.kwargs

        assert settings["top_p"] == 0.8
        assert settings["top_k"] == 0


# Check KV caching.
def test_cache_enabled(generator):

    with patch.object(
        generator.model,
        "generate",
        wraps=generator.model.generate,
    ) as mock_generate:

        generator.generate(
            "Hello",
            max_new_tokens=3,
        )

        assert mock_generate.call_args.kwargs["use_cache"]


# Check invalid prompts.
@pytest.mark.parametrize(
    "prompt",
    ["", " ", None, 123],
)
def test_invalid_prompt(generator, prompt):

    with pytest.raises(ValueError):
        generator.generate(prompt)


# Check invalid generation lengths.
@pytest.mark.parametrize(
    "length",
    [0, -1, 1.5],
)
def test_invalid_length(generator, length):

    with pytest.raises(ValueError):

        generator.generate(
            "Hello",
            max_new_tokens=length,
        )


# Check invalid strategies.
def test_invalid_strategy(generator):

    with pytest.raises(ValueError):

        generator.generate(
            "Hello",
            strategy="unknown",
        )


# Check invalid temperatures.
@pytest.mark.parametrize(
    "temperature",
    [0, -1, float("inf"), float("nan")],
)
def test_invalid_temperature(generator, temperature):

    with pytest.raises(ValueError):

        generator.generate(
            "Hello",
            temperature=temperature,
        )


# Check invalid Top-K values.
@pytest.mark.parametrize("top_k", [0, -1, 1.5])
def test_invalid_top_k(generator, top_k):

    with pytest.raises(ValueError):

        generator.generate(
            "Hello",
            top_k=top_k,
        )


# Check invalid Top-P values.
@pytest.mark.parametrize("top_p", [0, -0.5, 1.5])
def test_invalid_top_p(generator, top_p):

    with pytest.raises(ValueError):

        generator.generate(
            "Hello",
            top_p=top_p,
        )


# Check the context length.
def test_context_limit(generator):

    with pytest.raises(ValueError):

        generator.generate(
            "Hello",
            max_new_tokens=30,
        )


# Check strategy comparison.
def test_compare_strategies(generator):

    results = generator.compare_strategies(
        "Hello",
        max_new_tokens=3,
    )

    assert len(results) == 4

    assert [result["strategy"] for result in results] == [
        "greedy",
        "temperature",
        "top_k",
        "top_p",
    ]


# Check that all comparison results use the same prompt.
def test_comparison_prompt(generator):

    results = generator.compare_strategies(
        "Artificial intelligence",
        max_new_tokens=3,
    )

    for result in results:

        assert result["prompt"] == "Artificial intelligence"
