# Creates synthetic workloads for individual load-testing accounts.

import random
from datetime import UTC, datetime, timedelta

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from evalarena.database.models import (
    Dataset,
    DatasetVersion,
    EvaluationMetric,
    Experiment,
    Job,
    ModelVersion,
)
from evalarena.database.models.auth import User
from scripts.load_testing.seed_database import (
    EVALUATION_PROTOCOL,
    create_database_engine,
    generate_id,
    get_or_create,
)
from scripts.load_testing.target import load_target
from scripts.load_testing.verify_data import USER_EMAILS


def distribute_data():
    engine = create_database_engine()
    generator = random.Random(42)
    now = datetime.now(UTC)

    try:
        with Session(engine) as session, session.begin():
            # Protect the original application database.
            if session.scalar(text("SELECT current_database()")) != load_target().database:
                raise RuntimeError("Unsafe database")

            users = session.scalars(
                select(User)
                .where(
                    User.email.in_(USER_EMAILS),
                    User.active.is_(True),
                    User.role == "engineer",
                )
                .order_by(User.email)
            ).all()

            if len(users) != 100:
                raise RuntimeError("Expected 100 test users")

            # Reuse the existing synthetic model catalog.
            model_versions = session.scalars(
                select(ModelVersion.id)
                .where(
                    ModelVersion.configuration["synthetic"].as_boolean().is_(True),
                    ModelVersion.configuration["version_verified"].as_boolean().is_(True),
                )
                .order_by(ModelVersion.id)
            ).all()

            if not model_versions:
                raise RuntimeError("No synthetic models found")

            for index, user in enumerate(users, start=1):
                prefix = f"distributed-{user.email}"
                dataset_versions = []

                # Create two datasets for each user.
                for dataset_index in range(2):
                    dataset = get_or_create(
                        session,
                        Dataset,
                        generate_id(f"{prefix}-dataset-{dataset_index}"),
                        owner_id=user.id,
                        name=(f"Synthetic User {index} Dataset {dataset_index + 1}"),
                        task_type="classification",
                        description="Synthetic load-testing dataset",
                    )

                    # Create three versions of each dataset.
                    for version in range(1, 4):
                        dataset_version = get_or_create(
                            session,
                            DatasetVersion,
                            generate_id(f"{prefix}-dataset-{dataset_index}-v{version}"),
                            dataset_id=dataset.id,
                            version=f"v{version}",
                            total_samples=generator.randint(1000, 100000),
                            configuration={
                                "synthetic": True,
                                "version_verified": True,
                            },
                        )

                        dataset_versions.append(dataset_version.id)

                # Create ten completed experiments per user.
                for experiment_index in range(10):
                    started_at = now - timedelta(minutes=10 - experiment_index)

                    finished_at = started_at + timedelta(seconds=10)

                    experiment = get_or_create(
                        session,
                        Experiment,
                        generate_id(f"{prefix}-experiment-{experiment_index}"),
                        owner_id=user.id,
                        name=(f"Synthetic User {index} Experiment {experiment_index + 1}"),
                        model_version_id=generator.choice(model_versions),
                        dataset_version_id=dataset_versions[experiment_index % 6],
                        experiment_type="classification",
                        evaluation_protocol=EVALUATION_PROTOCOL,
                        status="completed",
                        configuration={"synthetic": True},
                        description="Synthetic benchmark result",
                        created_at=started_at,
                        started_at=started_at,
                        finished_at=finished_at,
                    )

                    # Create five evaluation metrics.
                    for metric in (
                        "accuracy",
                        "precision",
                        "recall",
                        "f1_score",
                        "loss",
                    ):
                        value = (
                            generator.uniform(0.01, 1.0)
                            if metric == "loss"
                            else generator.uniform(0.6, 0.99)
                        )

                        get_or_create(
                            session,
                            EvaluationMetric,
                            generate_id(f"{prefix}-experiment-{experiment_index}-{metric}"),
                            experiment_id=experiment.id,
                            name=metric,
                            value=round(value, 6),
                            split="test",
                        )

                    # Create five historical jobs per user.
                    if experiment_index < 5:
                        get_or_create(
                            session,
                            Job,
                            generate_id(f"{prefix}-job-{experiment_index}"),
                            owner_id=user.id,
                            task_id=str(generate_id(f"{prefix}-task-{experiment_index}")),
                            job_type="classical_training",
                            status="completed",
                            progress=100,
                            attempt_count=1,
                            max_retries=3,
                            configuration={"synthetic": True},
                            result={"synthetic": True},
                            experiment_id=experiment.id,
                            created_at=started_at,
                            queued_at=started_at,
                            started_at=started_at,
                            finished_at=finished_at,
                        )

                if index % 10 == 0:
                    print(f"Prepared data for {index}/100 users")

        print("\nDATA DISTRIBUTION COMPLETED")
        print("Users: 100")
        print("Datasets: 200")
        print("Dataset versions: 600")
        print("Experiments: 1000")
        print("Evaluation metrics: 5000")
        print("Jobs: 500")

    finally:
        engine.dispose()


if __name__ == "__main__":
    distribute_data()
