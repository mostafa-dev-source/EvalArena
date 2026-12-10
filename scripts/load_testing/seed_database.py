# Generates synthetic database records for EvalArena scalability testing.

import os
import random
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, uuid5

from sqlalchemy import create_engine, select, text
from sqlalchemy.engine import URL
from sqlalchemy.orm import Session

from evalarena.database.models import (
    Dataset,
    DatasetVersion,
    EvaluationMetric,
    Experiment,
    Job,
    Model,
    ModelVersion,
)
from evalarena.database.models.auth import User
from scripts.load_testing.target import load_target

RANDOM_SEED = 42

MODEL_COUNT = 20
DATASET_COUNT = 20
VERSIONS_PER_RECORD = 3
EXPERIMENT_COUNT = 1000
JOB_COUNT = 500

EVALUATION_PROTOCOL = "synthetic-load-test-v1"

random_generator = random.Random(RANDOM_SEED)


def generate_id(name):
    # Generate consistent IDs to prevent duplicate records.
    return uuid5(NAMESPACE_URL, f"evalarena-load-test/{name}")


def create_database_engine():
    # Prevent accidental modification of the original database.
    load_target().validate_database_settings()
    if not os.environ.get("DB_PASSWORD"):
        raise RuntimeError("Set DB_PASSWORD for the isolated load database.")

    url = URL.create(
        "postgresql+psycopg",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.environ["DB_HOST"],
        port=int(os.environ["DB_PORT"]),
        database=os.environ["DB_NAME"],
    )

    return create_engine(url, hide_parameters=True, connect_args={"connect_timeout": 5})


def get_or_create(session, record_type, record_id, **values):
    # Reuse existing synthetic records on repeated executions.
    record = session.get(record_type, record_id)

    if record is None:
        record = record_type(id=record_id, **values)
        session.add(record)
        session.flush()

    return record


def get_test_user(session):
    # Retrieve the existing dedicated load-testing account.
    user = session.scalar(select(User).where(User.email == "loadtest@evalarena.test"))

    if user is None:
        raise RuntimeError("Load-testing account not found")

    return user


def seed_models(session):
    model_versions = []

    for index in range(MODEL_COUNT):
        model = get_or_create(
            session,
            Model,
            generate_id(f"model-{index}"),
            name=f"Synthetic Load Model {index + 1}",
            framework="scikit-learn",
            model_type="classification",
            description="Synthetic scalability fixture",
        )

        for version in range(1, VERSIONS_PER_RECORD + 1):
            model_version = get_or_create(
                session,
                ModelVersion,
                generate_id(f"model-{index}-version-{version}"),
                model_id=model.id,
                version=f"v{version}",
                parameter_count=random_generator.randint(100, 100000),
                size_bytes=random_generator.randint(10000, 10000000),
                configuration={
                    "synthetic": True,
                    "version_verified": True,
                },
            )

            model_versions.append(model_version.id)

    return model_versions


def seed_datasets(session, owner_id):
    dataset_versions = []

    for index in range(DATASET_COUNT):
        dataset = get_or_create(
            session,
            Dataset,
            generate_id(f"dataset-{index}"),
            owner_id=owner_id,
            name=f"Synthetic Load Dataset {index + 1}",
            task_type="classification",
            description="Synthetic scalability fixture",
        )

        for version in range(1, VERSIONS_PER_RECORD + 1):
            dataset_version = get_or_create(
                session,
                DatasetVersion,
                generate_id(f"dataset-{index}-version-{version}"),
                dataset_id=dataset.id,
                version=f"v{version}",
                total_samples=random_generator.randint(1000, 100000),
                configuration={
                    "synthetic": True,
                    "version_verified": True,
                },
            )

            dataset_versions.append(dataset_version.id)

    return dataset_versions


def seed_experiments(
    session,
    owner_id,
    model_versions,
    dataset_versions,
):
    experiment_ids = []
    now = datetime.now(UTC)

    for index in range(EXPERIMENT_COUNT):
        started_at = now - timedelta(minutes=EXPERIMENT_COUNT - index)

        finished_at = started_at + timedelta(seconds=10)

        experiment = get_or_create(
            session,
            Experiment,
            generate_id(f"experiment-{index}"),
            owner_id=owner_id,
            name=f"Synthetic Experiment {index + 1}",
            model_version_id=random_generator.choice(model_versions),
            dataset_version_id=dataset_versions[index % len(dataset_versions)],
            experiment_type="classification",
            evaluation_protocol=EVALUATION_PROTOCOL,
            status="completed",
            configuration={
                "synthetic": True,
                "random_state": RANDOM_SEED,
            },
            description="Synthetic result, not actual training",
            created_at=started_at,
            started_at=started_at,
            finished_at=finished_at,
        )

        experiment_ids.append(experiment.id)

        # Generate five synthetic evaluation metrics.
        metrics = {
            "accuracy": random_generator.uniform(0.6, 0.99),
            "precision": random_generator.uniform(0.6, 0.99),
            "recall": random_generator.uniform(0.6, 0.99),
            "f1": random_generator.uniform(0.6, 0.99),
            "loss": random_generator.uniform(0.01, 1.0),
        }

        for name, value in metrics.items():
            get_or_create(
                session,
                EvaluationMetric,
                generate_id(f"experiment-{index}-metric-{name}"),
                experiment_id=experiment.id,
                name=name,
                value=round(value, 6),
                split="test",
            )

    return experiment_ids


def seed_jobs(session, owner_id, experiment_ids):
    now = datetime.now(UTC)

    for index in range(JOB_COUNT):
        started_at = now - timedelta(minutes=JOB_COUNT - index)

        finished_at = started_at + timedelta(seconds=10)

        get_or_create(
            session,
            Job,
            generate_id(f"job-{index}"),
            owner_id=owner_id,
            task_id=str(generate_id(f"task-{index}")),
            job_type="classical_training",
            status="completed",
            priority=5,
            progress=100,
            attempt_count=1,
            max_retries=3,
            configuration={"synthetic": True},
            result={"synthetic": True},
            experiment_id=experiment_ids[index],
            created_at=started_at,
            queued_at=started_at,
            started_at=started_at,
            finished_at=finished_at,
        )


def main():
    random_generator.seed(RANDOM_SEED)
    engine = create_database_engine()

    try:
        # Commit everything together or roll back on failure.
        with Session(engine) as session, session.begin():
            database = session.execute(text("SELECT current_database()")).scalar_one()

            if database != load_target().database:
                raise RuntimeError("Incorrect database")

            user = get_test_user(session)

            print("Seeding models...")
            model_versions = seed_models(session)

            print("Seeding datasets...")
            dataset_versions = seed_datasets(session, user.id)

            print("Seeding experiments and metrics...")
            experiment_ids = seed_experiments(
                session,
                user.id,
                model_versions,
                dataset_versions,
            )

            print("Seeding jobs...")
            seed_jobs(session, user.id, experiment_ids)

            leaderboard_dataset_id = dataset_versions[0]

        print("\nDATABASE SEEDING COMPLETED")
        print(f"Models: {MODEL_COUNT}")
        print(f"Model versions: {len(model_versions)}")
        print(f"Datasets: {DATASET_COUNT}")
        print(f"Dataset versions: {len(dataset_versions)}")
        print(f"Experiments: {len(experiment_ids)}")
        print(f"Metrics: {len(experiment_ids) * 5}")
        print(f"Jobs: {JOB_COUNT}")

        print("\nLEADERBOARD CONFIGURATION")
        print(f"Dataset version ID: {leaderboard_dataset_id}")
        print(f"Evaluation protocol: {EVALUATION_PROTOCOL}")

    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
