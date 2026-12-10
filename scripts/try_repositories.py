# Verifies repository operations against real PostgreSQL.

from uuid import uuid4

from evalarena.database.connection import session_scope

from evalarena.database.repositories import (
    ModelRepository,
    ModelVersionRepository,
    DatasetRepository,
    DatasetVersionRepository,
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

            # Create temporary verification records.
            model = models.create(
                name=f"VerificationModel-{suffix}",
                framework="scikit-learn",
                model_type="classification",
            )

            version = versions.create(
                model_id=model.id,
                version="1.0.0",
                configuration={"verification": True},
            )

            dataset = datasets.create(
                name=f"VerificationDataset-{suffix}",
                task_type="classification",
            )

            dataset_version = dataset_versions.create(
                dataset_id=dataset.id,
                version="1.0.0",
                total_samples=150,
            )

            # Verify that all records can be retrieved.
            assert models.get_by_id(model.id) is not None

            assert models.get_by_name(model.name).id == model.id

            assert versions.get_version(
                model.id, "1.0.0"
            ).id == version.id

            assert datasets.get_by_name(
                dataset.name
            ).id == dataset.id

            assert dataset_versions.get_version(
                dataset.id, "1.0.0"
            ).id == dataset_version.id

            assert len(versions.get_versions(model.id)) == 1

            assert len(
                dataset_versions.get_versions(dataset.id)
            ) == 1

            print("=== EvalArena Repository Verification ===")
            print("Model creation: SUCCESS")
            print("Model versioning: SUCCESS")
            print("Dataset creation: SUCCESS")
            print("Dataset versioning: SUCCESS")
            print("Database queries: SUCCESS")

            # Roll back to avoid storing fake experiment data.
            raise VerificationRollback()

    except VerificationRollback:
        pass

    # Verify that the transaction was actually rolled back.
    with session_scope() as session:

        models = ModelRepository(session)
        datasets = DatasetRepository(session)

        assert models.get_by_name(
            f"VerificationModel-{suffix}"
        ) is None

        assert datasets.get_by_name(
            f"VerificationDataset-{suffix}"
        ) is None

        print("Transaction rollback: SUCCESS")

    print("Repository verification: PASSED")


if __name__ == "__main__":
    main()