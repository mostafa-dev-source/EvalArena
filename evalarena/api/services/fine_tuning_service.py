# Fine-tunes local language models and records the checkpoint and database outcome.
from hashlib import sha256
import json
import shutil

from pathlib import Path
from threading import Lock
from tempfile import mkdtemp
from uuid import UUID, uuid4

from evalarena.database.services.experiment_service import (
    ExperimentMeasurements, ExperimentPersistenceService, ExperimentSpecification,
    MetricMeasurement, TrainingMeasurement,
)

from sklearn.model_selection import train_test_split

from evalarena.llm.pretrained_model import (
    PretrainedLanguageModel,
)

from evalarena.llm.fine_tuner import (
    LanguageModelFineTuner,
)

from evalarena.data.language_dataset import (
    LanguageDataset,
    load_language_texts,
)

from evalarena.api.schemas.llm import (
    FineTuningRequest,
)
from evalarena.training.advanced_trainer import TrainingProgressCallback


class FineTuningService:

    def __init__(
        self,
        model_path="checkpoints/evalarena-gpt2",
        dataset_path="datasets/evalarena_training.json",
        output_directory="checkpoints/fine_tuned",
        *,
        persistence: ExperimentPersistenceService | None = None,
    ):

        self.persistence = persistence
        self.model_path = Path(model_path)

        self.dataset_path = Path(dataset_path)

        self.output_directory = Path(
            output_directory
        )

        # Prevent simultaneous training within this service.
        self.lock = Lock()

    def prepare_datasets(
        self,
        tokenizer,
        max_length,
    ):

        # Load the existing training dataset.
        texts = load_language_texts(
            self.dataset_path
        )

        # Remove exact duplicate examples.
        texts = list(
            dict.fromkeys(
                text.strip()
                for text in texts
            )
        )

        # Ensure enough examples for splitting.
        if len(texts) < 5:

            raise ValueError(
                "At least five unique examples required."
            )

        # Separate training and validation examples.
        train_texts, validation_texts = (
            train_test_split(
                texts,
                test_size=0.2,
                random_state=42,
            )
        )

        # Reuse our existing language dataset class.
        train_dataset = LanguageDataset(
            texts=train_texts,
            tokenizer=tokenizer,
            max_length=max_length,
        )

        validation_dataset = LanguageDataset(
            texts=validation_texts,
            tokenizer=tokenizer,
            max_length=max_length,
        )

        return train_dataset, validation_dataset

    def save_checkpoint(
        self,
        tuner,
        output_path,
        report_json,
    ):

        # Create the checkpoint storage directory.
        self.output_directory.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Never overwrite an existing checkpoint.
        if output_path.exists():

            raise FileExistsError(
                "Checkpoint already exists."
            )

        # Save into a temporary directory first.
        temporary_path = Path(
            mkdtemp(
                prefix=".pending-",
                dir=self.output_directory,
            )
        )

        try:

            # Save model weights and tokenizer.
            tuner.save_model(
                str(temporary_path)
            )

            # Save the experiment report.
            report_path = (
                temporary_path
                / "training_report.json"
            )

            report_path.write_text(
                report_json,
                encoding="utf-8",
            )

            # Verify required checkpoint files.
            required_files = [
                "config.json",
                "model.safetensors",
                "tokenizer.json",
                "training_report.json",
            ]

            for filename in required_files:

                file_path = (
                    temporary_path / filename
                )

                if (
                    not file_path.is_file()
                    or file_path.stat().st_size == 0
                ):

                    raise RuntimeError(
                        "Incomplete checkpoint."
                    )

            # Check again before publishing.
            if output_path.exists():

                raise FileExistsError(
                    "Checkpoint already exists."
                )

            # Publish the completed checkpoint.
            temporary_path.rename(output_path)

        finally:

            # Clean up temporary files after failure.
            if temporary_path.exists():

                shutil.rmtree(temporary_path)

    def fine_tune(
        self, request: FineTuningRequest, progress_callback: TrainingProgressCallback | None = None,
    ) -> dict:
        if self.persistence is None:
            return self._fine_tune(request, progress_callback=progress_callback)
        checksum = sha256(self.dataset_path.read_bytes()).hexdigest()
        specification = ExperimentSpecification(
            model_name="EvalArena-GPT2", model_version="fine-tuned-" + uuid4().hex,
            dataset_name=self.dataset_path.stem, dataset_version="sha256-" + checksum[:32],
            dataset_checksum=checksum, parameters=request.model_dump(),
            framework="pytorch", experiment_type="llm_fine_tuning",
            evaluation_protocol=f"language-validation-20-seed-42-max-{request.max_length}",
        )
        def train_and_measure(experiment_id: UUID) -> tuple[dict, ExperimentMeasurements]:
            report = self._fine_tune(request, experiment_id=experiment_id, progress_callback=progress_callback)
            metrics = [
                MetricMeasurement(name=name, value=report[stage][name], split=f"validation_{stage}")
                for stage in ("before", "after") for name in ("loss", "perplexity")
            ]
            parameter_info = report["parameter_info"]
            metrics.append(MetricMeasurement(
                name="trainable_parameter_count", value=parameter_info["trainable_parameters"],
                split="training", unit="parameters",
            ))
            return report, ExperimentMeasurements(
                metrics=metrics, parameter_count=parameter_info.get("total_parameters"),
                training=TrainingMeasurement(
                    training_seconds=report["training_time"], epochs_trained=report["epochs_trained"],
                    hyperparameters=report["configuration"], history=report["history"],
                ),
                artifact_path=str(self.output_directory / experiment_id.hex),
                details={"checkpoint_manifest": "training_report.json",
                         "training_examples": report["training_examples"],
                         "validation_examples": report["validation_examples"]},
            )

        experiment_id, report = self.persistence.execute_with_id(specification, train_and_measure)
        return {**report, "experiment_id": experiment_id.hex}

    def _fine_tune(
        self,
        request: FineTuningRequest,
        *, experiment_id: UUID | None = None,
        progress_callback: TrainingProgressCallback | None = None,
    ):

        with self.lock:

            # Verify that the original model exists.
            if not self.model_path.is_dir():

                raise RuntimeError(
                    "Original model unavailable."
                )

            # Verify that the training dataset exists.
            if not self.dataset_path.is_file():

                raise FileNotFoundError(
                    "Training dataset unavailable."
                )

            # Generate a unique experiment ID.
            run_id = (experiment_id or uuid4()).hex

            output_path = (
                self.output_directory / run_id
            )

            # Load an independent model instance.
            # Never modify the active inference model.
            model = PretrainedLanguageModel(
                model_name=str(
                    self.model_path.resolve()
                ),
                device="cpu",
            )

            model.load()

            # Prepare training and validation datasets.
            train_data, validation_data = (
                self.prepare_datasets(
                    tokenizer=model.tokenizer,
                    max_length=request.max_length,
                )
            )

            # Reuse our existing fine-tuning engine.
            tuner = LanguageModelFineTuner(
                model
            )

            # Execute fine-tuning.
            result = tuner.fine_tune(
                train_dataset=train_data,
                validation_dataset=validation_data,
                epochs=request.epochs,
                batch_size=request.batch_size,
                learning_rate=request.learning_rate,
                num_layers=request.num_layers,
                seed=request.seed,
                **({"progress_callback": progress_callback} if progress_callback else {}),
            )

            # Build the complete experiment report.
            report = {
                "run_id": run_id,

                "model_name": "EvalArena-GPT2",

                "configuration": (
                    request.model_dump()
                ),

                "training_examples": len(
                    train_data
                ),

                "validation_examples": len(
                    validation_data
                ),

                **result,
            }

            # Reject NaN and infinite metrics.
            report_json = json.dumps(
                report,
                indent=4,
                allow_nan=False,
            )

            # Safely publish the new checkpoint.
            self.save_checkpoint(
                tuner=tuner,
                output_path=output_path,
                report_json=report_json,
            )

            return report
