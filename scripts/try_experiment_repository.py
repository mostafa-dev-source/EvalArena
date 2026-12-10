# Verifies the complete experiment repository workflow.

from uuid import uuid4

from evalarena.database.connection import session_scope

from evalarena.database.repositories import (
    ModelRepository,
    ModelVersionRepository,
    DatasetRepository,
    DatasetVersionRepository,
    ExperimentRepository,
    TrainingRunRepository,
    EvaluationMetricRepository,
    BenchmarkRepository,
)


class VerificationRollback(Exception):
    pass


def main():

    suffix = uuid4().hex

    try:

        with session_scope() as session:

            models = ModelRepository(session)
            versions = ModelVersionRepository(session)
            datasets = DatasetRepository(session)
            dataset_versions = DatasetVersionRepository(session)

            experiments = ExperimentRepository(session)
            training = TrainingRunRepository(session)
            metrics = EvaluationMetricRepository(session)
            benchmarks = BenchmarkRepository(session)

            # Register a temporary model.
            model = models.create(
                name=f"VerificationModel-{suffix}",
                framework="scikit-learn",
                model_type="classification",
            )

            version = versions.create(
                model_id=model.id,
                version="1.0.0",
            )

            # Register a temporary dataset.
            dataset = datasets.create(
                name=f"VerificationDataset-{suffix}",
                task_type="classification",
            )

            dataset_version = dataset_versions.create(
                dataset_id=dataset.id,
                version="1.0.0",
                total_samples=150,
            )

            # Create a new experiment.
            experiment = experiments.create(
                name="Repository verification",
                model_version_id=version.id,
                dataset_version_id=dataset_version.id,
                experiment_type="classification",
                configuration={"verification": True},
            )

            assert experiment.status == "pending"

            experiment_id = experiment.id

            print("Experiment creation: SUCCESS")

            # Start the experiment.
            experiments.update_status(
                experiment_id,
                "running",
            )

            assert experiment.started_at is not None

            print("Experiment lifecycle: SUCCESS")

            # Store synthetic verification results.
            training.create(
                experiment_id=experiment_id,
                training_seconds=0.25,
                hyperparameters={"max_iter": 1000},
            )

            metrics.add_metric(
                experiment_id=experiment_id,
                name="accuracy",
                value=0.98,
            )

            metrics.add_metric(
                experiment_id=experiment_id,
                name="f1",
                value=0.97,
            )

            benchmarks.create(
                experiment_id=experiment_id,
                benchmark_type="inference",
                sample_count=100,
                average_latency_ms=2.5,
                p95_latency_ms=4.2,
                device="CPU",
            )

            print("Training storage: SUCCESS")
            print("Metric storage: SUCCESS")
            print("Benchmark storage: SUCCESS")

            # Complete the experiment.
            experiments.update_status(
                experiment_id,
                "completed",
            )

            details = experiments.get_details(
                experiment_id
            )

            assert details.status == "completed"
            assert details.finished_at is not None
            assert len(details.training_runs) == 1
            assert len(details.metrics) == 2
            assert len(details.benchmarks) == 1

            print("Relationship queries: SUCCESS")

            # Verify experiment filtering.
            filtered = experiments.filter_experiments(
                status="completed",
                model_version_id=version.id,
            )

            assert len(filtered) == 1

            print("Experiment filtering: SUCCESS")

            # Verify the database leaderboard.
            leaderboard = experiments.get_leaderboard(
                dataset_version_id=dataset_version.id,
            )

            assert len(leaderboard) == 1
            assert leaderboard[0]["rank"] == 1
            assert leaderboard[0]["score"] == 0.98

            print("Database leaderboard: SUCCESS")

            # Reject an invalid status transition.
            try:

                experiments.update_status(
                    experiment_id,
                    "running",
                )

            except ValueError:
                print("Lifecycle protection: SUCCESS")

            else:
                raise AssertionError(
                    "Invalid transition was accepted"
                )

            # Remove all temporary verification records.
            raise VerificationRollback()

    except VerificationRollback:
        pass

    # Verify that no synthetic experiment was saved.
    with session_scope() as session:

        experiments = ExperimentRepository(session)

        assert experiments.get_by_id(
            experiment_id
        ) is None

        print("Transaction rollback: SUCCESS")

    print("Experiment repository: PASSED")


if __name__ == "__main__":
    main()