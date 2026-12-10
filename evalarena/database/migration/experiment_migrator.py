# Validates, imports and verifies immutable historical experiment JSON files.

from datetime import datetime, timezone, tzinfo
from hashlib import sha256
import json
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from evalarena.agents.security import redact
from evalarena.database.connection import session_scope
from evalarena.database.models import Dataset, DatasetVersion, Experiment, Model, ModelVersion
from evalarena.database.repositories import (
    EvaluationMetricRepository, ExperimentRepository, TrainingRunRepository,
)
from evalarena.database.repositories.catalog_registration import register_catalog_record
from evalarena.database.services.experiment_service import TransactionFactory
from evalarena.database.migration.legacy_schema import LegacyExperiment


class DryRunRollback(Exception):
    pass


class HistoricalTimezoneRequired(ValueError):
    pass


class HistoricalConflict(ValueError):
    pass


def unique_json_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON object field")
    return fields


class ExperimentMigrator:
    LEGACY_VERSION = "legacy-unknown"
    LAST_WRITE_TOLERANCE_SECONDS = 2
    MODEL_FRAMEWORKS = {
        "LogisticRegression": "scikit-learn",
        "DecisionTree": "scikit-learn",
        "RandomForest": "scikit-learn",
        "IrisNeuralNetwork": "pytorch",
        "RegularizedIrisNetwork": "pytorch",
    }

    def __init__(self, source_directory: str | Path = "experiments", *,
                 legacy_timezone: tzinfo | None = None, transaction: TransactionFactory = session_scope):
        self.source_directory = Path(source_directory)
        self.legacy_timezone = legacy_timezone
        self.transaction = transaction

    def read_experiment(self, file_path: Path) -> tuple[LegacyExperiment, dict, str]:
        with file_path.open("rb") as source:
            raw_bytes = source.read(2_000_001)
        if len(raw_bytes) > 2_000_000:
            raise ValueError("Historical file exceeds the import size limit")
        original_record = json.loads(raw_bytes, object_pairs_hook=unique_json_fields)
        json.dumps(original_record, allow_nan=False)
        return LegacyExperiment.model_validate(original_record), original_record, sha256(raw_bytes).hexdigest()

    def normalize_timestamp(self, timestamp: datetime) -> datetime:
        if timestamp.utcoffset() is not None:
            return timestamp.astimezone(timezone.utc)
        if self.legacy_timezone is None:
            raise HistoricalTimezoneRequired("An explicit historical timezone is required")
        instants = {
            timestamp.replace(tzinfo=self.legacy_timezone, fold=fold).astimezone(timezone.utc)
            for fold in (0, 1)
        }
        valid_instants = {instant for instant in instants
                          if instant.astimezone(self.legacy_timezone).replace(tzinfo=None) == timestamp}
        if len(valid_instants) != 1:
            raise HistoricalTimezoneRequired("Ambiguous or nonexistent local time needs a fixed UTC offset")
        return valid_instants.pop()

    def register_model(self, session: Session, record: LegacyExperiment) -> ModelVersion:
        model = register_catalog_record(
            session, Model, ("name",), name=record.model,
            framework=self.MODEL_FRAMEWORKS.get(record.model, "unknown"),
            model_type="classification" if record.dataset == "Iris" else "unknown",
        )
        return register_catalog_record(
            session, ModelVersion, ("model_id", "version"), model_id=model.id,
            version=self.LEGACY_VERSION, configuration={"version_verified": False, "source": "legacy_json"},
        )

    def register_dataset(self, session: Session, record: LegacyExperiment) -> DatasetVersion:
        dataset = register_catalog_record(
            session, Dataset, ("name",), name=record.dataset,
            task_type="classification" if record.dataset == "Iris" else "unknown",
        )
        return register_catalog_record(
            session, DatasetVersion, ("dataset_id", "version"), dataset_id=dataset.id,
            version=self.LEGACY_VERSION, configuration={"version_verified": False, "source": "legacy_json"},
        )

    def migrate_record(self, session: Session, record: LegacyExperiment, original_record: dict, checksum: str) -> str:
        # Lock the source identity across PostgreSQL sessions for the whole transaction.
        lock_key = int.from_bytes(record.experiment_id.bytes[:8], byteorder="big", signed=True)
        session.execute(select(func.pg_advisory_xact_lock(lock_key)))
        experiments = ExperimentRepository(session)
        existing = experiments.get_details(record.experiment_id)
        if existing is not None:
            self.verify_record(existing, record, original_record, checksum)
            return "skipped"

        timestamp = self.normalize_timestamp(record.timestamp)
        model_version = self.register_model(session, record)
        dataset_version = self.register_dataset(session, record)
        experiment = experiments.create(
            id=record.experiment_id, name=f"{record.model} - {record.dataset}"[:200],
            model_version_id=model_version.id, dataset_version_id=dataset_version.id,
            experiment_type="classification" if record.dataset == "Iris" else "unknown",
            status="completed", created_at=timestamp,
            configuration={
                "source": "legacy_json", "legacy_sha256": checksum,
                "parameters": redact(record.parameters), "original_record": redact(original_record),
                "legacy_inference_time": record.inference_time, "evaluation_protocol_verified": False,
            },
        )
        if record.accuracy is not None:
            EvaluationMetricRepository(session).add_metric(
                experiment_id=experiment.id, name="accuracy", value=record.accuracy,
                split="legacy_unknown", unit="ratio",
            )
        if record.training_time is not None:
            TrainingRunRepository(session).create(
                experiment_id=experiment.id, training_seconds=record.training_time,
                hyperparameters=redact(record.parameters),
            )
        return "imported"

    def verify_record(self, experiment: Experiment, record: LegacyExperiment, original_record: dict,
                      checksum: str, *, verify_timestamp: bool = True) -> bool:
        """Verify the fingerprint and persisted measurements, with an explicit timezone status."""
        configuration = experiment.configuration
        accuracy_values = [metric.value for metric in experiment.metrics
                           if metric.name == "accuracy" and metric.split == "legacy_unknown"]
        training_seconds = [training.training_seconds for training in experiment.training_runs]
        stored_inference = configuration.get("legacy_inference_time", configuration.get("legacy_inference_time_seconds"))
        if (
            configuration.get("legacy_sha256") != checksum
            or configuration.get("original_record") != redact(original_record)
            or configuration.get("parameters") != redact(record.parameters)
            or experiment.status != "completed" or experiment.evaluation_protocol is not None
            or experiment.model_version.model.name != record.model
            or experiment.model_version.version != self.LEGACY_VERSION
            or experiment.dataset_version is None or experiment.dataset_version.version != self.LEGACY_VERSION
            or experiment.dataset_version.dataset.name != record.dataset
            or accuracy_values != ([] if record.accuracy is None else [record.accuracy])
            or training_seconds != ([] if record.training_time is None else [record.training_time])
            or stored_inference != record.inference_time
        ):
            raise HistoricalConflict("Persisted data disagrees with the historical source")
        if not verify_timestamp or (self.legacy_timezone is None and record.timestamp.utcoffset() is None):
            return False
        if experiment.created_at != self.normalize_timestamp(record.timestamp):
            raise HistoricalConflict("Stored timestamp disagrees with the confirmed historical offset")
        return True

    def reconcile_timestamps(self, previous_offset: timezone, *, dry_run: bool = True) -> dict:
        """Correct a prior offset after proving source, file time, and existing row identity."""
        if self.legacy_timezone is None:
            raise HistoricalTimezoneRequired("A verified historical timezone is required")
        records = {}
        for file_path in sorted(self.source_directory.glob("*.json")):
            record, original_record, checksum = self.read_experiment(file_path)
            if record.timestamp.utcoffset() is not None:
                raise HistoricalConflict("Timestamp correction requires naive historical records")
            corrected = self.normalize_timestamp(record.timestamp)
            previous = record.timestamp.replace(tzinfo=previous_offset).astimezone(timezone.utc)
            last_write = datetime.fromtimestamp(file_path.stat().st_mtime, timezone.utc)
            if abs((last_write - corrected).total_seconds()) > self.LAST_WRITE_TOLERANCE_SECONDS:
                raise HistoricalConflict(f"File write time cannot confirm the offset for {file_path.name}")
            if record.experiment_id in records:
                raise HistoricalConflict("Timestamp correction requires unique source IDs")
            records[record.experiment_id] = (record, original_record, checksum, corrected, previous, last_write)
        if not records:
            raise HistoricalConflict("No historical experiment files found")
        report = {"dry_run": dry_run, "verified": len(records), "would_correct": 0,
                  "corrected": 0, "already_correct": 0}

        # Keep the entire correction atomic and acquire row locks in stable UUID order.
        with self.transaction() as session:
            for experiment_id, evidence in sorted(records.items()):
                record, original_record, checksum, corrected, previous, last_write = evidence
                experiment = session.scalar(select(Experiment).where(
                    Experiment.id == experiment_id,
                ).with_for_update().execution_options(populate_existing=True))
                if experiment is None:
                    raise HistoricalConflict("Historical experiment is missing")
                self.verify_record(experiment, record, original_record, checksum, verify_timestamp=False)
                if experiment.created_at == corrected:
                    report["already_correct"] += 1
                    continue
                if (
                    experiment.created_at != previous
                    or "legacy_timestamp_reconciliation" in experiment.configuration
                ):
                    raise HistoricalConflict("Stored timestamp differs from the expected prior conversion")
                if dry_run:
                    report["would_correct"] += 1
                    continue
                experiment.configuration = {
                    **experiment.configuration,
                    "legacy_timestamp_reconciliation": {
                        "previous_created_at_utc": previous.isoformat(),
                        "corrected_created_at_utc": corrected.isoformat(),
                        "source_last_write_utc": last_write.isoformat(),
                        "source_sha256": checksum,
                        "method": "original_file_last_write",
                    },
                }
                experiment.created_at = corrected
                report["corrected"] += 1
        return report

    def migrate(self, dry_run: bool = True, *, verify_existing: bool = False, validate_only: bool = False) -> dict:
        if not self.source_directory.is_dir():
            raise FileNotFoundError("Historical experiment directory not found")
        files = sorted(self.source_directory.glob("*.json"))
        report = {
            "dry_run": dry_run, "verify_existing": verify_existing, "validate_only": validate_only,
            "total_files": len(files), "validated": 0, "imported": 0, "would_import": 0,
            "skipped": 0, "failed": 0, "timestamp_unverified": 0, "errors": [], "checksums": {},
        }
        fingerprints = {}
        valid_records = []
        for file_path in files:
            try:
                record, original_record, checksum = self.read_experiment(file_path)
                if record.experiment_id in fingerprints and fingerprints[record.experiment_id] != checksum:
                    raise HistoricalConflict("Source files share an ID with different contents")
                report["checksums"][file_path.name] = checksum
                report["validated"] += 1
                if record.experiment_id in fingerprints:
                    report["skipped"] += 1
                    continue
                fingerprints[record.experiment_id] = checksum
                valid_records.append((file_path, record, original_record, checksum))
                if not verify_existing and not validate_only:
                    self.normalize_timestamp(record.timestamp)
            except (OSError, ValueError, TypeError) as error:
                report["failed"] += 1
                report["errors"].append({"file": file_path.name, "error_type": type(error).__name__})
        # Reject invalid input before any file can change database state.
        if report["failed"] or validate_only:
            return report

        for file_path, record, original_record, checksum in valid_records:
            try:
                with self.transaction() as session:
                    if verify_existing:
                        existing = ExperimentRepository(session).get_details(record.experiment_id)
                        if existing is None:
                            raise HistoricalConflict("Historical experiment is missing")
                        verified = self.verify_record(existing, record, original_record, checksum)
                        report["timestamp_unverified"] += int(not verified)
                        report["skipped"] += 1
                        continue
                    result = self.migrate_record(session, record, original_record, checksum)
                    if dry_run:
                        raise DryRunRollback()
                report[result] += 1
            except DryRunRollback:
                report["would_import" if result == "imported" else result] += 1
            except Exception as error:
                report["failed"] += 1
                report["errors"].append({"file": file_path.name, "error_type": type(error).__name__})
        return report
