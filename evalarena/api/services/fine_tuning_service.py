
import json
import shutil

from pathlib import Path
from threading import Lock
from tempfile import mkdtemp
from uuid import uuid4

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


class FineTuningService:

    def __init__(
        self,
        model_path="checkpoints/evalarena-gpt2",
        dataset_path="datasets/evalarena_training.json",
        output_directory="checkpoints/fine_tuned",
    ):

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
        self,
        request: FineTuningRequest,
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
            run_id = uuid4().hex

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
