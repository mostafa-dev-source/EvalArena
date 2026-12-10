# Verifies fixture counts, stable identities, and ownership in the isolated load database.

import json
from collections import Counter, defaultdict

from sqlalchemy import select, text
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
from scripts.load_testing.seed_database import EVALUATION_PROTOCOL, create_database_engine, generate_id
from scripts.load_testing.target import load_target

USER_EMAILS = tuple(f"loaduser{index:03d}@evalarena.test" for index in range(1, 101))
BASELINE_EMAIL = "loadtest@evalarena.test"
EXPECTED = {
    "models": 20,
    "model_versions": 60,
    "datasets": 220,
    "dataset_versions": 660,
    "experiments": 2000,
    "evaluation_metrics": 10000,
    "jobs": 1000,
    "users": 101,
}


def read_fixtures(session: Session) -> tuple[dict, list[str]]:
    if session.scalar(text("SELECT current_database()")) != load_target().database:
        raise RuntimeError("Refusing to inspect a different database.")
    models = (Model, ModelVersion, Dataset, DatasetVersion, Experiment, EvaluationMetric, Job, User)
    rows = {model.__tablename__: list(session.scalars(select(model))) for model in models}
    counts = {name: len(records) for name, records in rows.items()}
    problems = [
        f"{name}: expected {count}, found {counts[name]}"
        for name, count in EXPECTED.items()
        if counts[name] != count
    ]
    by_email = {user.email: user for user in rows["users"]}
    owner_counts = defaultdict(Counter)
    for dataset in rows["datasets"]:
        owner_counts[dataset.owner_id]["datasets"] += 1
    datasets = {row.id: row for row in rows["datasets"]}
    versions = {row.id: row for row in rows["dataset_versions"]}
    for version in versions.values():
        owner_counts[datasets[version.dataset_id].owner_id]["versions"] += 1
    experiments = {row.id: row for row in rows["experiments"]}
    for experiment in experiments.values():
        owner_counts[experiment.owner_id]["experiments"] += 1
        if (
            experiment.evaluation_protocol != EVALUATION_PROTOCOL
            or experiment.configuration.get("synthetic") is not True
            or experiment.owner_id
            != datasets[versions[experiment.dataset_version_id].dataset_id].owner_id
        ):
            problems.append(f"Experiment {experiment.id} has incorrect ownership or synthetic labeling.")
    for metric in rows["evaluation_metrics"]:
        owner_counts[experiments[metric.experiment_id].owner_id]["metrics"] += 1
    for job in rows["jobs"]:
        if job.configuration.get("synthetic") is not True:
            continue
        owner_counts[job.owner_id]["jobs"] += 1
        if (
            job.result.get("synthetic") is not True
            or job.status != "completed"
            or job.experiment_id not in experiments
            or job.owner_id != experiments[job.experiment_id].owner_id
        ):
            problems.append(f"Historical job {job.id} has incorrect ownership or synthetic labeling.")

    for email in (BASELINE_EMAIL, *USER_EMAILS):
        user = by_email.get(email)
        if not user or not user.active or user.role != "engineer":
            problems.append(f"{email} is missing or inactive or has the wrong role.")
            continue
        expected = Counter(datasets=2, versions=6, experiments=10, metrics=50, jobs=5)
        if email == BASELINE_EMAIL:
            expected = Counter(datasets=20, versions=60, experiments=1000, metrics=5000, jobs=500)
        elif any(
            (dataset := datasets.get(generate_id(f"distributed-{email}-dataset-{index}"))) is None
            or dataset.owner_id != user.id
            for index in range(2)
        ):
            problems.append(f"{email} is missing its deterministic dataset IDs.")
        if owner_counts[user.id] != expected:
            problems.append(
                f"{email} fixture counts {dict(owner_counts[user.id])} differ from {dict(expected)}."
            )

    return {
        "counts": counts,
        "total": sum(counts.values()),
        "active_engineers": sum(
            email in by_email and by_email[email].active and by_email[email].role == "engineer"
            for email in USER_EMAILS
        ),
        "pgvector": session.scalar(text("SELECT extversion FROM pg_extension WHERE extname = 'vector'")),
        "alembic": session.scalar(text("SELECT version_num FROM alembic_version")),
    }, problems


if __name__ == "__main__":
    engine = create_database_engine()
    try:
        with Session(engine) as session:
            report, problems = read_fixtures(session)
        print(json.dumps({**report, "issues": len(problems), "examples": problems[:10]}, indent=2))
        raise SystemExit(bool(problems))
    finally:
        engine.dispose()
