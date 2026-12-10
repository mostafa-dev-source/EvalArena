
import json
import pytest

from pathlib import Path
from unittest.mock import Mock, patch
from pydantic import ValidationError

from evalarena.api.schemas.llm import (
    FineTuningRequest,
)

from evalarena.api.services.fine_tuning_service import (
    FineTuningService,
)


# ==========================================
# FIXTURES
# ==========================================


@pytest.fixture
def service(tmp_path):

    model_path = tmp_path / "original_model"
    model_path.mkdir()

    (model_path / "config.json").write_text(
        '{"model_type": "gpt2"}',
        encoding="utf-8",
    )

    dataset_path = tmp_path / "training.json"

    dataset_path.write_text(
        json.dumps([
            f"Training example {i}"
            for i in range(10)
        ]),
        encoding="utf-8",
    )

    return FineTuningService(
        model_path=model_path,
        dataset_path=dataset_path,
        output_directory=tmp_path / "fine_tuned",
    )


@pytest.fixture
def mock_engine():

    with patch(
        "evalarena.api.services.fine_tuning_service.PretrainedLanguageModel"
    ) as model_class, patch(
        "evalarena.api.services.fine_tuning_service.LanguageModelFineTuner"
    ) as tuner_class, patch(
        "evalarena.api.services.fine_tuning_service.LanguageDataset"
    ) as dataset_class:

        # Avoid loading a real tokenizer or dataset.
        dataset_class.side_effect = (
            lambda texts, **kwargs: texts
        )

        tuner = tuner_class.return_value

        # Simulate a successful training result.
        tuner.fine_tune.return_value = {
            "before": {
                "loss": 3.0,
                "perplexity": 20.08,
            },
            "after": {
                "loss": 2.0,
                "perplexity": 7.39,
            },
            "history": {
                "train_loss": [2.5],
                "validation_loss": [2.0],
                "validation_perplexity": [7.39],
            },
            "parameter_info": {
                "total_parameters": 1000,
                "trainable_parameters": 100,
            },
            "training_time": 1.5,
            "epochs_trained": 1,
            "loss_improvement": 1.0,
            "improved": True,
        }

        # Simulate checkpoint files without saving
        # a real language model.
        def fake_save(directory):

            directory = Path(directory)

            for filename in [
                "config.json",
                "model.safetensors",
                "tokenizer.json",
            ]:

                (directory / filename).write_text(
                    "mock checkpoint content",
                    encoding="utf-8",
                )

            return str(directory)

        tuner.save_model.side_effect = fake_save

        yield model_class, tuner


# ==========================================
# CONFIGURATION TESTS
# ==========================================


def test_valid_configuration():

    request = FineTuningRequest()

    assert request.epochs == 1
    assert request.batch_size == 2


@pytest.mark.parametrize(
    "payload",
    [
        {"epochs": 0},
        {"epochs": 6},
        {"batch_size": 0},
        {"batch_size": 100},
        {"learning_rate": -0.01},
        {"learning_rate": float("inf")},
        {"learning_rate": float("nan")},
        {"num_layers": 0},
        {"num_layers": 10},
        {"max_length": 1000},
        {"seed": -1},
        {"output_directory": "../"},
    ],
)
def test_invalid_configuration(payload):

    with pytest.raises(ValidationError):

        FineTuningRequest(**payload)


# ==========================================
# TRAINING TESTS
# ==========================================


def test_successful_training(
    service,
    mock_engine,
):

    result = service.fine_tune(
        FineTuningRequest()
    )

    assert result["run_id"]

    assert result["model_name"] == "EvalArena-GPT2"

    assert result["improved"] is True

    assert result["training_examples"] == 8

    assert result["validation_examples"] == 2

    assert result["loss_improvement"] == 1.0

    model_class, tuner = mock_engine

    model_class.return_value.load.assert_called_once()

    tuner.fine_tune.assert_called_once()


def test_missing_model(service):

    service.model_path = (
        service.model_path / "missing"
    )

    with pytest.raises(
        RuntimeError,
        match="Original model unavailable",
    ):

        service.fine_tune(
            FineTuningRequest()
        )


def test_insufficient_data(service):

    service.dataset_path.write_text(
        json.dumps([
            "Example one",
            "Example two",
        ]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        service.prepare_datasets(
            tokenizer=Mock(),
            max_length=32,
        )


def test_duplicate_removal(
    service,
    mock_engine,
):

    service.dataset_path.write_text(
        json.dumps(
            [
                f"Example {i}"
                for i in range(10)
            ] * 2
        ),
        encoding="utf-8",
    )

    train, validation = service.prepare_datasets(
        tokenizer=Mock(),
        max_length=32,
    )

    # Verify that duplicates were removed.
    assert len(train) + len(validation) == 10

    # Verify that the splits do not overlap.
    assert not set(train).intersection(validation)


# ==========================================
# EXPERIMENT REPORT TESTS
# ==========================================


def test_training_report_saved(
    service,
    mock_engine,
):

    result = service.fine_tune(
        FineTuningRequest()
    )

    report_path = (
        service.output_directory
        / result["run_id"]
        / "training_report.json"
    )

    assert report_path.exists()

    report = json.loads(
        report_path.read_text(
            encoding="utf-8"
        )
    )

    assert report == result


def test_unique_run_ids(
    service,
    mock_engine,
):

    first = service.fine_tune(
        FineTuningRequest()
    )

    second = service.fine_tune(
        FineTuningRequest()
    )

    assert first["run_id"] != second["run_id"]

    first_path = (
        service.output_directory
        / first["run_id"]
    )

    second_path = (
        service.output_directory
        / second["run_id"]
    )

    assert first_path.is_dir()
    assert second_path.is_dir()


# ==========================================
# CHECKPOINT PROTECTION TESTS
# ==========================================


def test_original_model_unchanged(
    service,
    mock_engine,
):

    original = (
        service.model_path
        / "config.json"
    )

    before = original.read_bytes()

    service.fine_tune(
        FineTuningRequest()
    )

    assert original.read_bytes() == before


def test_checkpoint_save_called(
    service,
    mock_engine,
):

    _, tuner = mock_engine

    result = service.fine_tune(
        FineTuningRequest()
    )

    # Verify that saving happened exactly once.
    tuner.save_model.assert_called_once()

    # Verify that the model was initially saved
    # into a temporary directory.
    temporary_path = Path(
        tuner.save_model.call_args.args[0]
    )

    assert temporary_path.name.startswith(
        ".pending-"
    )

    assert not temporary_path.exists()

    # Verify the final checkpoint directory.
    checkpoint_path = (
        service.output_directory
        / result["run_id"]
    )

    assert checkpoint_path.is_dir()

    required_files = [
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "training_report.json",
    ]

    for filename in required_files:

        file_path = checkpoint_path / filename

        assert file_path.is_file()

        assert file_path.stat().st_size > 0

    # Verify that temporary directories were removed.
    assert not list(
        service.output_directory.glob(
            ".pending-*"
        )
    )


def test_non_finite_metrics(
    service,
    mock_engine,
):

    _, tuner = mock_engine

    tuner.fine_tune.return_value[
        "training_time"
    ] = float("nan")

    with pytest.raises(ValueError):

        service.fine_tune(
            FineTuningRequest()
        )

    tuner.save_model.assert_not_called()

    assert not service.output_directory.exists()


# ==========================================
# FAILURE RECOVERY TESTS
# ==========================================


def test_failed_checkpoint_save(
    service,
    mock_engine,
):

    _, tuner = mock_engine

    # Simulate a disk failure during saving.
    tuner.save_model.side_effect = OSError(
        "Simulated disk failure"
    )

    with pytest.raises(
        OSError,
        match="Simulated disk failure",
    ):

        service.fine_tune(
            FineTuningRequest()
        )

    # No incomplete checkpoint should remain.
    assert not list(
        service.output_directory.iterdir()
    )


def test_incomplete_checkpoint(
    service,
    mock_engine,
):

    _, tuner = mock_engine

    # Simulate saving without creating model files.
    tuner.save_model.side_effect = None

    tuner.save_model.return_value = None

    with pytest.raises(
        RuntimeError,
        match="Incomplete checkpoint",
    ):

        service.fine_tune(
            FineTuningRequest()
        )

    # Verify that incomplete files were cleaned up.
    assert not list(
        service.output_directory.iterdir()
    )


def test_training_failure(
    service,
    mock_engine,
):

    _, tuner = mock_engine

    # Simulate a failure during training.
    tuner.fine_tune.side_effect = RuntimeError(
        "Simulated training failure"
    )

    with pytest.raises(
        RuntimeError,
        match="Simulated training failure",
    ):

        service.fine_tune(
            FineTuningRequest()
        )

    # A failed model must never be saved.
    tuner.save_model.assert_not_called()

    assert not service.output_directory.exists()
