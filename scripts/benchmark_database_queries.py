# Measures real PostgreSQL query plans and API query counts on an isolated workload.

import argparse
import json
from statistics import median
from time import perf_counter

from sqlalchemy import event, select, text

from evalarena.database.config import get_database_settings
from evalarena.database.connection import get_engine, session_scope
from evalarena.database.models import Experiment
from evalarena.database.repositories import ExperimentRepository
from evalarena.database.services.experiment_query_service import ExperimentQueryService


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=15, choices=range(1, 101), metavar="1..100")
    parser.add_argument("--seed-rows", type=int, default=0, choices=range(1001), metavar="0..1000")
    arguments = parser.parse_args()
    settings = get_database_settings()
    if arguments.seed_rows and (
        settings.db_host not in {"127.0.0.1", "localhost", "::1"}
        or not settings.db_name.startswith("evalarena_") or not settings.db_name.endswith("_test")
    ):
        parser.error("Synthetic records require a dedicated local evalarena_*_test database")

    with session_scope() as session:
        source = session.execute(select(
            Experiment.model_version_id, Experiment.dataset_version_id, Experiment.evaluation_protocol,
        ).where(
            Experiment.evaluation_protocol.in_((
                "iris-holdout-20-seed-42", "iris-holdout-20-validation-25-seed-42",
            )), Experiment.status == "completed",
            Experiment.experiment_type == "classification",
        ).order_by(Experiment.id).limit(1)).first()
        if source is None:
            parser.error("Run an Iris training experiment on the selected database first")
        model_version_id, dataset_version_id, protocol = source
        if arguments.seed_rows:
            protocol = "synthetic-query-benchmark"
            session.execute(text("""
                WITH inserted AS (
                    INSERT INTO experiments
                        (id, name, model_version_id, dataset_version_id, experiment_type,
                         evaluation_protocol, status, configuration, started_at, finished_at)
                    SELECT gen_random_uuid(), 'Synthetic query fixture', :model, :dataset,
                           'classification', :protocol, 'completed', '{}', clock_timestamp(), clock_timestamp()
                    FROM generate_series(1, :count)
                    RETURNING id
                )
                INSERT INTO evaluation_metrics (id, experiment_id, name, value, split, unit)
                SELECT gen_random_uuid(), id, 'accuracy', 0.5, 'test', 'ratio' FROM inserted
            """), {"model": model_version_id, "dataset": dataset_version_id,
                   "protocol": protocol, "count": arguments.seed_rows})

    statement = ExperimentRepository.leaderboard_statement(
        dataset_version_id, evaluation_protocol=protocol, limit=20,
    )
    elapsed = []
    query_counts = {}
    engine = get_engine()
    if arguments.seed_rows:
        # Refresh planner estimates after loading a new fixture into small tables.
        with engine.begin() as connection:
            connection.exec_driver_sql("ANALYZE experiments, evaluation_metrics")
    with engine.connect() as connection:
        connection.execute(text("SET TRANSACTION READ ONLY"))
        compiled = statement.compile(dialect=connection.dialect, compile_kwargs={"literal_binds": True})
        plan = connection.exec_driver_sql(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {compiled}").scalar()[0]
        for _ in range(arguments.runs):
            started = perf_counter()
            connection.execute(statement).all()
            elapsed.append((perf_counter() - started) * 1000)
    query_count = 0

    def record_query(*_):
        nonlocal query_count
        query_count += 1

    event.listen(engine, "before_cursor_execute", record_query)
    try:
        with session_scope() as session:
            for page_size in (5, 50):
                query_count = 0
                ExperimentQueryService(session).list_experiments(limit=page_size)
                query_counts[page_size] = query_count
    finally:
        event.remove(engine, "before_cursor_execute", record_query)
    print(json.dumps({
        "synthetic_rows_inserted": arguments.seed_rows, "evaluation_protocol": protocol,
        "driver_query_median_ms": median(elapsed), "runs": len(elapsed),
        "planning_ms": plan["Planning Time"], "execution_ms": plan["Execution Time"],
        "shared_hit_blocks": plan["Plan"]["Shared Hit Blocks"],
        "shared_read_blocks": plan["Plan"]["Shared Read Blocks"],
        "experiment_listing_queries": query_counts,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
