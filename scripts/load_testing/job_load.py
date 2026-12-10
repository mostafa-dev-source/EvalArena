# Measures real neural training jobs on dedicated Celery queues and prefork workers.

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import mkdtemp
from uuid import uuid4

from sqlalchemy import select, text

from evalarena.database.connection import session_scope
from evalarena.database.models import Job, User
from evalarena.database.repositories.job_repository import JobRepository
from evalarena.jobs.celery_app import celery_app
from evalarena.jobs.config import get_job_settings
from evalarena.jobs.job_service import JobService
from evalarena.scalability.metrics import latency_summary
from scripts.load_testing.seed_database import create_database_engine
from scripts.load_testing.target import load_target
from scripts.load_testing.verify_data import USER_EMAILS


def _wait_for_worker(worker, hostname):
    deadline = time.monotonic() + 45
    while worker.poll() is None and time.monotonic() < deadline:
        if celery_app.control.ping(destination=[hostname], timeout=1):
            return
        time.sleep(0.5)
    raise RuntimeError("The dedicated benchmark worker failed to start. Check its log.")


def _jobs(count):
    with session_scope() as session:
        owners = list(
            session.scalars(
                select(User.id)
                .where(
                    User.email.in_(USER_EMAILS[:count]), User.active.is_(True), User.role == "engineer"
                )
                .order_by(User.email)
            )
        )
        if len(owners) != count:
            raise RuntimeError("The requested synthetic engineer accounts are missing.")
        repo = JobRepository(session)
        jobs = []
        for owner in owners:
            job = repo.create_job("neural_training", {"epochs": 2}, priority=5, max_retries=0)
            job.owner_id = owner
            # Reserve these deliveries so the existing dispatcher leaves them on the benchmark queue.
            job.dispatch_after = datetime.now(UTC) + timedelta(hours=1)
            session.flush()
            repo.mark_queued(job.id)
            jobs.append((job.id, job.task_id))
        return jobs


def measure(directory: Path, concurrency: int, count: int):
    key = f"evalarena-load-{uuid4().hex[:10]}"
    hostname = f"{key}@{socket.gethostname()}"
    jobs = []
    with (directory / f"worker_{concurrency}.log").open("w", encoding="utf-8") as log:
        worker = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "celery",
                "-A",
                "evalarena.jobs.celery_app:celery_app",
                "worker",
                "--queues",
                key,
                "--hostname",
                hostname,
                "--pool=prefork",
                "--concurrency",
                str(concurrency),
                "--loglevel=INFO",
            ],
            env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"},
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_for_worker(worker, hostname)
            # Queue one warm-up per worker slot before starting the batch clock.
            jobs = _jobs(concurrency)
            task = JobService.TASK_REGISTRY["neural_training"]
            warmups = [
                celery_app.send_task(task, kwargs={"job_id": str(job)}, task_id=task_id, queue=key)
                for job, task_id in jobs
            ]
            if any(warmup.get(timeout=120)["status"] != "completed" for warmup in warmups):
                raise RuntimeError("A warm-up training job did not complete.")

            measured_jobs = _jobs(count)
            jobs.extend(measured_jobs)
            started = time.monotonic()
            pending = [
                celery_app.send_task(task, kwargs={"job_id": str(job)}, task_id=task_id, queue=key)
                for job, task_id in measured_jobs
            ]
            messages = [
                result.get(timeout=max(1, 180 - (time.monotonic() - started)), propagate=False)
                for result in pending
            ]
            elapsed = time.monotonic() - started
        finally:
            try:
                for job_id, _ in jobs:
                    state = JobService().get_job(job_id)
                    if state.status in {"queued", "running", "retrying"}:
                        JobService().cancel_job(job_id)
            finally:
                worker.terminate()
                try:
                    worker.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    worker.kill()
                    worker.wait()

    with session_scope() as session:
        rows = list(
            session.scalars(select(Job).where(Job.id.in_([job_id for job_id, _ in measured_jobs])))
        )
        completed = [
            row
            for row in rows
            if row.status == "completed" and row.progress == 100 and row.experiment_id
        ]
        attempts = sorted(row.attempt_count for row in rows)
        statuses = [row.status for row in rows]
        queue_ms = [(row.started_at - row.queued_at).total_seconds() * 1000 for row in completed]
        training_ms = [(row.finished_at - row.started_at).total_seconds() * 1000 for row in completed]
        intervals = [(row.started_at, row.finished_at) for row in completed]
        peak = max(
            (
                sum(other_start <= start < other_end for other_start, other_end in intervals)
                for start, _ in intervals
            ),
            default=0,
        )
    return {
        "worker_concurrency": concurrency,
        "peak_concurrent_jobs": peak,
        "warmups": concurrency,
        "jobs": count,
        "completed": len(completed),
        "worker_results_completed": sum(
            isinstance(item, dict) and item.get("status") == "completed" for item in messages
        ),
        "wall_seconds": elapsed,
        "jobs_per_second": len(completed) / elapsed,
        "attempts": attempts,
        "terminal_statuses": statuses,
        "queue_latency": latency_summary(queue_ms) if queue_ms else {},
        "training_latency": latency_summary(training_ms) if training_ms else {},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()
    if (
        sys.platform != "linux"
        or not 1 <= args.jobs <= 20
        or not all(1 <= n <= 4 for n in args.concurrency)
    ):
        parser.error("Use Linux prefork, 1-4 worker slots, and 1-20 jobs.")
    engine = create_database_engine()
    try:
        with engine.connect() as connection:
            if connection.scalar(text("SELECT current_database()")) != load_target().database:
                raise RuntimeError("Unsafe database target.")
    finally:
        engine.dispose()
    settings = get_job_settings()
    redis_port = load_target().redis_port
    if (settings.redis_broker_url, settings.redis_result_backend) != tuple(
        f"redis://127.0.0.1:{redis_port}/{database}" for database in (0, 1)
    ):
        raise RuntimeError("Use the Redis broker and backend for the selected load-test profile.")
    directory = Path(mkdtemp(prefix="celery-", dir="reports/scalability"))
    results = []
    for concurrency in args.concurrency:
        results.append(measure(directory, concurrency, args.jobs))
        (directory / "benchmark.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(results[-1]), flush=True)
    print(directory)
    raise SystemExit(
        any(row["jobs"] != row["completed"] or set(row["attempts"]) != {1} for row in results)
    )


if __name__ == "__main__":
    main()
