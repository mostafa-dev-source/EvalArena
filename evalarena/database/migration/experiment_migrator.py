# Migrates historical JSON experiments into PostgreSQL safely.

import json
import hashlib

from datetime import timezone
from pathlib import Path

from sqlalchemy import select, func
from sqlalchemy.dialects.postgresql import insert

from evalarena.database.connection import session_scope

from evalarena.database.models import (
    Model,
    ModelVersion,
    Dataset,
    DatasetVersion,
)

from evalarena.database.repositories import (
    ExperimentRepository,
    TrainingRunRepository,
    EvaluationMetricRepository,
)

from evalarena.database.migration.legacy_schema import (
    LegacyExperiment,
)


class DryRunRollback(Exception):
    pass


class ExperimentMigrator:

    LEGACY_VERSION = "legacy-unknown"

    MODEL_FRAMEWORKS = {
        "LogisticRegression": "scikit-learn",
        "DecisionTree": "scikit-learn",
        "RandomForest": "scikit-learn",
        "IrisNeuralNetwork": "pytorch",
        "RegularizedIrisNetwork": "pytorch",
    }

    def __init__(
        self,
        source_directory="experiments",
        *,
        legacy_timezone,
    ):

        self.source_directory = Path(source_directory)
        self.legacy_timezone = legacy_timezone

    def read_experiment(self, file_path):

        # Read the original file without modifying it.
        raw_bytes = file_path.read_bytes()

        raw_data = json.loads(raw_bytes)

        # Reject invalid JSON values such as NaN.
        json.dumps(raw_data, allow_nan=False)

        record = LegacyExperiment.model_validate(raw_data)

        # Preserve a fingerprint for duplicate detection.
        checksum = hashlib.sha256(raw_bytes).hexdigest()

        return record, raw_data, checksum

    def normalize_timestamp(self, timestamp):

        # Historical timestamps may not include timezone information.
        if timestamp.tzinfo is None:

            timestamp = timestamp.replace(
                tzinfo=self.legacy_timezone
            )

        return timestamp.astimezone(timezone.utc)

    def get_or_create(
        self,
        session,
        table,
        conflict_columns,
        **values,
    ):

        # PostgreSQL handles concurrent duplicate insertions.
        statement = (
            insert(table)
            .values(**values)
            .on_conflict_do_nothing(
                index_elements=conflict_columns
            )
        )

        session.execute(statement)

        conditions = [
            getattr(table, column) == values[column]
            for column in conflict_columns
        ]

        return session.scalars(
            select(table).where(*conditions)
        ).one()

    def register_model(self, session, record):

        framework = self.MODEL_FRAMEWORKS.get(
            record.model,
            "unknown",
        )

        model = self.get_or_create(
            session,
            Model,
            ["name"],
            name=record.model,
            framework=framework,
            model_type=(
                "classification"
                if record.dataset == "Iris"
                else "unknown"
            ),
        )

        version = self.get_or_create(
            session,
            ModelVersion,
            ["model_id", "version"],
            model_id=model.id,
            version=self.LEGACY_VERSION,
            configuration={
                "version_verified": False,
                "source": "legacy_json",
            },
        )

        return version

    def register_dataset(self, session, record):

        dataset = self.get_or_create(
            session,
            Dataset,
            ["name"],
            name=record.dataset,
            task_type=(
                "classification"
                if record.dataset == "Iris"
                else "unknown"
            ),
        )

        version = self.get_or_create(
            session,
            DatasetVersion,
            ["dataset_id", "version"],
            dataset_id=dataset.id,
            version=self.LEGACY_VERSION,
            configuration={
                "version_verified": False,
                "source": "legacy_json",
            },
        )

        return version

    def migrate_record(
        self,
        session,
        record,
        raw_data,
        checksum,
    ):

        experiments = ExperimentRepository(session)
        training = TrainingRunRepository(session)
        metrics = EvaluationMetricRepository(session)

        # Serialize concurrent imports of the same experiment.
        lock_key = int.from_bytes(
            record.experiment_id.bytes[:8],
            byteorder="big",
            signed=True,
        )

        session.execute(
            select(func.pg_advisory_xact_lock(lock_key))
        )

        existing = experiments.get_by_id(
            record.experiment_id
        )

        if existing is not None:

            previous_checksum = existing.configuration.get(
                "legacy_sha256"
            )

            if previous_checksum == checksum:
                return "skipped"

            raise ValueError(
                "Experiment ID exists with different source data"
            )

        model_version = self.register_model(
            session,
            record,
        )

        dataset_version = self.register_dataset(
            session,
            record,
        )

        timestamp = self.normalize_timestamp(
            record.timestamp
        )

        # Historical records represent saved experiment results.
        experiment = experiments.create(
            id=record.experiment_id,
            name=f"{record.model} - {record.dataset}",
            model_version_id=model_version.id,
            dataset_version_id=dataset_version.id,
            experiment_type=(
                "classification"
                if record.dataset == "Iris"
                else "unknown"
            ),
            status="completed",
            created_at=timestamp,
            configuration={
                "source": "legacy_json",
                "legacy_sha256": checksum,
                "parameters": record.parameters,
                "original_record": raw_data,
                "legacy_inference_time_seconds": (
                    record.inference_time
                ),
                "evaluation_protocol_verified": False,
            },
        )

        # Preserve accuracy without assuming an undocumented split.
        metrics.add_metric(
            experiment_id=experiment.id,
            name="accuracy",
            value=record.accuracy,
            split="legacy_unknown",
            unit="ratio",
        )

        # Only create training results when a measurement exists.
        if record.training_time is not None:

            training.create(
                experiment_id=experiment.id,
                training_seconds=record.training_time,
                hyperparameters=record.parameters,
            )

        return "imported"

    def migrate(self, dry_run=True):

        if not self.source_directory.is_dir():
            raise FileNotFoundError(
                "Experiment directory not found"
            )

        files = sorted(
            self.source_directory.glob("*.json")
        )

        report = {
            "dry_run": dry_run,
            "total_files": len(files),
            "imported": 0,
            "skipped": 0,
            "failed": 0,
            "errors": [],
        }

        for file_path in files:

            try:

                record, raw_data, checksum = (
                    self.read_experiment(file_path)
                )

                with session_scope() as session:

                    status = self.migrate_record(
                        session,
                        record,
                        raw_data,
                        checksum,
                    )

                    # Preview database changes without saving them.
                    if dry_run:
                        raise DryRunRollback()

                report[status] += 1

            except DryRunRollback:

                report[status] += 1

            except Exception as error:

                report["failed"] += 1

                report["errors"].append({
                    "file": file_path.name,
                    "error_type": type(error).__name__,
                })

        return report