
import math

import pytest
import torch

from unittest.mock import MagicMock

from transformers import GPT2Config, GPT2LMHeadModel

from evalarena.data.language_dataset import LanguageDataset
from evalarena.llm.fine_tuner import LanguageModelFineTuner


# Create a tiny pretrained model for testing.
@pytest.fixture
def pretrained():

    torch.manual_seed(42)

    config = GPT2Config(
        vocab_size=20,
        n_positions=16,
        n_embd=16,
        n_layer=2,
        n_head=4,
        eos_token_id=1,
        pad_token_id=0,
        bos_token_id=1,
    )

    wrapper = MagicMock()

    wrapper.model = GPT2LMHeadModel(config)
    wrapper.device = torch.device("cpu")
    wrapper.is_loaded.return_value = True

    wrapper.tokenizer.eos_token_id = 1
    wrapper.tokenizer.pad_token_id = 0

    # Return a fresh list for every tokenizer call.
    wrapper.tokenizer.encode.side_effect = (
        lambda *args, **kwargs: [2, 3, 4]
    )

    return wrapper


# Create the fine-tuner.
@pytest.fixture
def tuner(pretrained):

    return LanguageModelFineTuner(pretrained)


# Create the testing dataset.
@pytest.fixture
def dataset(pretrained):

    return LanguageDataset(
        [
            "EvalArena tests models",
            "AI learns patterns",
        ],
        pretrained.tokenizer,
        max_length=8,
    )


# Check fine-tuner creation.
def test_creation(tuner):

    assert isinstance(tuner, LanguageModelFineTuner)


# Check unloaded model handling.
def test_unloaded_model():

    wrapper = MagicMock()
    wrapper.is_loaded.return_value = False

    with pytest.raises(RuntimeError):
        LanguageModelFineTuner(wrapper)


# Check parameter freezing.
def test_freezing(tuner):

    tuner.configure_trainable_layers(1)

    for parameter in tuner.model.transformer.h[0].parameters():
        assert not parameter.requires_grad


# Check trainable final block.
def test_unfreezing(tuner):

    tuner.configure_trainable_layers(1)

    for parameter in tuner.model.transformer.h[-1].parameters():
        assert parameter.requires_grad


# Check frozen embeddings.
def test_frozen_embeddings(tuner):

    tuner.configure_trainable_layers(1)

    assert not tuner.model.transformer.wte.weight.requires_grad


# Check final normalization.
def test_final_normalization(tuner):

    tuner.configure_trainable_layers(1)

    for parameter in tuner.model.transformer.ln_f.parameters():
        assert parameter.requires_grad


# Check parameter statistics.
def test_parameter_info(tuner):

    info = tuner.configure_trainable_layers(1)

    assert info["trainable_parameters"] > 0
    assert info["frozen_parameters"] > 0

    assert info["total_parameters"] == (
        info["trainable_parameters"]
        + info["frozen_parameters"]
    )


# Check trainable percentage.
def test_trainable_percentage(tuner):

    info = tuner.configure_trainable_layers(1)

    expected = (
        info["trainable_parameters"]
        / info["total_parameters"]
        * 100
    )

    assert info["trainable_percentage"] == pytest.approx(
        expected
    )


# Check multiple trainable layers.
def test_multiple_layers(tuner):

    first = tuner.configure_trainable_layers(1)
    second = tuner.configure_trainable_layers(2)

    assert (
        second["trainable_parameters"]
        > first["trainable_parameters"]
    )


# Check invalid layer settings.
@pytest.mark.parametrize("layers", [0, -1, 3, 1.5])
def test_invalid_layers(tuner, layers):

    with pytest.raises(ValueError):
        tuner.configure_trainable_layers(layers)


# Check evaluation results.
def test_evaluate(tuner, dataset):

    result = tuner.evaluate(dataset)

    assert math.isfinite(result["loss"])
    assert result["loss"] >= 0
    assert result["perplexity"] >= 1


# Check perplexity calculation.
def test_perplexity(tuner, dataset):

    result = tuner.evaluate(dataset)

    assert result["perplexity"] == pytest.approx(
        math.exp(result["loss"])
    )


# Check valid token counting.
def test_evaluated_tokens(tuner, dataset):

    # Verify that both examples contain correct labels.
    expected_labels = [
        2, 3, 4, 1, -100, -100, -100, -100
    ]

    for example in dataset:

        assert example["labels"].tolist() == expected_labels

    # Calculate the number of valid targets.
    expected_tokens = sum(
        (example["labels"][1:] != -100).sum().item()
        for example in dataset
    )

    # Evaluate the model.
    result = tuner.evaluate(dataset)

    assert expected_tokens == 6
    assert result["evaluated_tokens"] == expected_tokens


# Check evaluation mode.
def test_evaluation_mode(tuner, dataset):

    tuner.evaluate(dataset)

    assert not tuner.model.training


# Check a complete training run.
def test_fine_tuning(tuner, dataset):

    result = tuner.fine_tune(
        dataset,
        dataset,
        epochs=2,
        batch_size=2,
    )

    assert result["epochs_trained"] == 2
    assert result["training_time"] > 0

    assert len(result["history"]["train_loss"]) == 2

    assert len(
        result["history"]["validation_loss"]
    ) == 2


# Check before-and-after measurements.
def test_comparison(tuner, dataset):

    result = tuner.fine_tune(
        dataset,
        dataset,
        epochs=1,
    )

    expected = (
        result["before"]["loss"]
        - result["after"]["loss"]
    )

    assert result["loss_improvement"] == pytest.approx(
        expected
    )

    assert result["improved"] == (expected > 0)


# Check that frozen weights remain unchanged.
def test_frozen_weights(tuner, dataset):

    before = (
        tuner.model.transformer.wte.weight
        .detach()
        .clone()
    )

    tuner.fine_tune(
        dataset,
        dataset,
        epochs=1,
    )

    after = tuner.model.transformer.wte.weight

    assert torch.equal(before, after)


# Check that trainable weights change.
def test_trainable_weights(tuner, dataset):

    parameter = next(
        tuner.model.transformer.h[-1].parameters()
    )

    before = parameter.detach().clone()

    tuner.fine_tune(
        dataset,
        dataset,
        epochs=1,
    )

    assert not torch.equal(before, parameter)


# Check invalid epoch settings.
@pytest.mark.parametrize("epochs", [0, -1, 1.5])
def test_invalid_epochs(tuner, dataset, epochs):

    with pytest.raises(ValueError):

        tuner.fine_tune(
            dataset,
            dataset,
            epochs=epochs,
        )


# Check invalid batch sizes.
@pytest.mark.parametrize("size", [0, -1, 1.5])
def test_invalid_batch_size(tuner, dataset, size):

    with pytest.raises(ValueError):

        tuner.fine_tune(
            dataset,
            dataset,
            batch_size=size,
        )


# Check invalid learning rates.
@pytest.mark.parametrize(
    "rate",
    [0, -0.1, float("inf"), float("nan")],
)
def test_invalid_learning_rate(tuner, dataset, rate):

    with pytest.raises(ValueError):

        tuner.fine_tune(
            dataset,
            dataset,
            learning_rate=rate,
        )


# Check empty training datasets.
def test_empty_training_dataset(tuner, dataset):

    with pytest.raises(ValueError):
        tuner.fine_tune([], dataset)


# Check empty validation datasets.
def test_empty_validation_dataset(tuner, dataset):

    with pytest.raises(ValueError):
        tuner.fine_tune(dataset, [])


# Check empty evaluation datasets.
def test_empty_evaluation_dataset(tuner):

    with pytest.raises(ValueError):
        tuner.evaluate([])


# Check model saving.
def test_save_model(tuner, tmp_path):

    output = tmp_path / "saved_model"

    tuner.save_model(output)

    assert (output / "config.json").exists()
    assert (output / "model.safetensors").exists()

    tuner.tokenizer.save_pretrained.assert_called_once_with(
        output
    )


# Check that the saved model can be loaded.
def test_reload_model(tuner, tmp_path):

    output = tmp_path / "saved_model"

    tuner.save_model(output)

    restored = GPT2LMHeadModel.from_pretrained(output)

    assert restored.config.vocab_size == 20

    for original, loaded in zip(
        tuner.model.parameters(),
        restored.parameters(),
    ):

        assert torch.equal(original, loaded)
