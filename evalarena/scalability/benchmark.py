# Measures PostgreSQL connection acquisition, scoped query plans, and vector index tradeoffs.

import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import mkdtemp
from time import perf_counter

from sqlalchemy import create_engine, event, func, select, text
from sqlalchemy.orm import Session, selectinload
from sqlalchemy.pool import NullPool

from evalarena.api.security_context import visible_to_principal, worker_owner
from evalarena.database.models import DatasetVersion, Experiment, ModelVersion, User
from evalarena.database.repositories.experiment_repository import ExperimentRepository
from evalarena.database.services.experiment_query_service import ExperimentQueryService
from evalarena.scalability.metrics import latency_summary
from scripts.load_testing.seed_database import EVALUATION_PROTOCOL, create_database_engine
from scripts.load_testing.target import load_target
from scripts.load_testing.verify_data import USER_EMAILS

VECTOR_SEARCH = """
    SELECT id FROM vector_benchmark
    ORDER BY embedding <=> CAST(:query AS vector) LIMIT :amount
"""
OWNER_PAGE = """
    SELECT id, name, created_at FROM experiments WHERE owner_id = :owner
    ORDER BY created_at DESC, id DESC LIMIT 20
"""
DB_STATS = """
    SELECT numbackends, xact_commit, xact_rollback, blks_read, blks_hit, temp_files, temp_bytes, deadlocks
    FROM pg_stat_database WHERE datname = current_database()
"""


def _plan(connection, sql, parameters):
    return connection.execute(
        text(f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}"), parameters
    ).scalar_one()[0]


def _nodes(node):
    yield node["Node Type"]
    for child in node.get("Plans", []):
        yield from _nodes(child)


def _vector_trials(connection, queries: list[str], k: int):
    samples, results = [], []
    for query in queries:
        started = perf_counter()
        results.append(set(connection.scalars(text(VECTOR_SEARCH), {"query": query, "amount": k})))
        samples.append((perf_counter() - started) * 1000)
    plan = _plan(connection, VECTOR_SEARCH, {"query": queries[0], "amount": k})
    return results, {**latency_summary(samples), "plan_nodes": list(_nodes(plan["Plan"])), "plan": plan}


def vector_benchmark(engine, row_count: int, dimensions: int = 128, repeats: int = 60) -> dict:
    generator = random.Random(69)

    def vector():
        return json.dumps(
            [round(generator.gauss(0, 1), 6) for _ in range(dimensions)], separators=(",", ":")
        )

    queries = [vector() for _ in range(repeats)]
    k = 10
    with engine.begin() as connection:
        # A transaction-local synthetic table keeps benchmark indexes away from RAG data.
        connection.exec_driver_sql(
            f"CREATE TEMP TABLE vector_benchmark (id bigint PRIMARY KEY, embedding vector({dimensions})) "
            "ON COMMIT DROP"
        )
        insert = text("INSERT INTO vector_benchmark VALUES (:id, CAST(:vector AS vector))")
        for start in range(0, row_count, 500):
            connection.execute(
                insert,
                [{"id": idx, "vector": vector()} for idx in range(start, min(start + 500, row_count))],
            )
        connection.exec_driver_sql("ANALYZE vector_benchmark")
        exact, baseline = _vector_trials(connection, queries, k)
        started = perf_counter()
        connection.exec_driver_sql(
            "CREATE INDEX vector_benchmark_hnsw ON vector_benchmark USING hnsw (embedding vector_cosine_ops)"
        )
        build_seconds = perf_counter() - started
        index_bytes = connection.scalar(text("SELECT pg_relation_size('vector_benchmark_hnsw')"))
        variants = {}
        for ef in (40, 100):
            connection.execute(
                text("SELECT set_config('hnsw.ef_search', :value, true)"), {"value": str(ef)}
            )
            approximate, evidence = _vector_trials(connection, queries, k)
            evidence["recall_at_10"] = (
                sum(len(left & right) / k for left, right in zip(exact, approximate, strict=True))
                / repeats
            )
            evidence["index_used"] = "Index Scan" in evidence["plan_nodes"]
            variants[str(ef)] = evidence
    return {
        "rows": row_count,
        "dimension": dimensions,
        "queries": repeats,
        "exact": baseline,
        "index_build_seconds": build_seconds,
        "index_bytes": index_bytes,
        "hnsw": variants,
    }


def pool_benchmark(url, workers: int, repetitions: int = 120) -> dict:
    results = {}
    for name, options in {
        "no_pool": {"poolclass": NullPool},
        "pool_5": {"pool_size": 5, "max_overflow": 0},
        "pool_10": {"pool_size": 10, "max_overflow": 0},
    }.items():
        engine = create_engine(url, hide_parameters=True, connect_args={"connect_timeout": 5}, **options)

        def query():
            started = perf_counter()
            with engine.connect() as connection:
                acquired = perf_counter()
                connection.execute(text("SELECT 1")).scalar_one()
            return (acquired - started) * 1000, (perf_counter() - started) * 1000

        try:
            started = perf_counter()
            with ThreadPoolExecutor(max_workers=workers) as executor:
                samples = list(executor.map(lambda _: query(), range(repetitions)))
            elapsed = perf_counter() - started
            waits, end_to_end = zip(*samples, strict=True)
            results[name] = {
                "checkout": latency_summary(waits),
                "end_to_end": latency_summary(end_to_end),
                "operations_per_second": repetitions / elapsed,
            }
        finally:
            engine.dispose()
    return {"threads": workers, "operations_per_variant": repetitions, "profiles": results}


def database_benchmark(engine) -> dict:
    with engine.connect() as connection:
        info = (
            connection.execute(
                text("""
            SELECT current_database() AS database, current_setting('server_version') AS postgres,
                   current_setting('max_connections')::int AS max_connections,
                   (SELECT extversion FROM pg_extension WHERE extname='vector') AS vector
        """)
            )
            .mappings()
            .one()
        )
        if info["database"] != load_target().database or info["vector"] is None:
            raise RuntimeError("Use the prepared load test database and pgvector extension.")
        stats = dict(connection.execute(text(DB_STATS)).mappings().one())
        owners = connection.execute(
            text("""
            SELECT u.id, e.dataset_version_id FROM users AS u JOIN experiments AS e ON e.owner_id=u.id
            WHERE u.email=:email AND e.evaluation_protocol=:protocol LIMIT 1
        """),
            {"email": USER_EMAILS[0], "protocol": EVALUATION_PROTOCOL},
        ).one_or_none()
        email = USER_EMAILS[0]
        if owners is None:
            email = "loadtest@evalarena.test"
            owners = connection.execute(
                text("""
                SELECT u.id, e.dataset_version_id FROM users AS u JOIN experiments AS e ON e.owner_id=u.id
                WHERE u.email=:email AND e.evaluation_protocol=:protocol LIMIT 1
            """),
                {"email": email, "protocol": EVALUATION_PROTOCOL},
            ).one()
        parameters = {
            "owner": owners.id,
            "version": owners.dataset_version_id,
            "protocol": EVALUATION_PROTOCOL,
        }
        with worker_owner(owners.id):
            statement = ExperimentRepository.leaderboard_statement(
                owners.dataset_version_id,
                limit=20,
                evaluation_protocol=EVALUATION_PROTOCOL,
            )
        compiled = statement.compile(connection, compile_kwargs={"render_postcompile": True})
        leaderboard_plan = connection.exec_driver_sql(
            "EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) " + compiled.string, compiled.params
        ).scalar_one()[0]
        plans = {
            "owner_page": _plan(connection, OWNER_PAGE, parameters),
            "leaderboard": leaderboard_plan,
        }
    return {**info, "sample_account": email, "snapshot": stats, "plans": plans}


def compare_experiment_loaders(engine, repeats: int = 40) -> dict:
    timings = {"selectin": [], "join_scalar": []}
    statements = {"selectin": [], "join_scalar": []}
    count = 0

    def count_statement(*_):
        nonlocal count
        count += 1

    def run(session: Session, variant: str):
        service = ExperimentQueryService(session)
        if variant == "join_scalar":
            return service.list_experiments()
        statement = (
            visible_to_principal(select(Experiment), Experiment)
            .options(
                selectinload(Experiment.model_version).selectinload(ModelVersion.model),
                selectinload(Experiment.dataset_version).selectinload(DatasetVersion.dataset),
                selectinload(Experiment.metrics),
                selectinload(Experiment.training_runs),
            )
            .order_by(Experiment.created_at.desc(), Experiment.id.desc())
            .limit(100)
        )
        total = session.scalar(
            visible_to_principal(select(func.count()).select_from(Experiment), Experiment)
        )
        return {
            "total": total,
            "experiments": [service.serialize(record) for record in session.scalars(statement)],
        }

    with Session(engine) as session:
        owners = list(
            session.scalars(select(User.id).where(User.email.in_(USER_EMAILS[:10])).order_by(User.email))
        )
    if len(owners) != 10:
        raise RuntimeError("The first ten synthetic engineer accounts are required.")
    event.listen(engine, "after_cursor_execute", count_statement)
    try:
        for index in range(repeats):
            outputs = {}
            variants = ("selectin", "join_scalar") if index % 2 else ("join_scalar", "selectin")
            with worker_owner(owners[index % len(owners)]):
                for variant in variants:
                    count = 0
                    started = perf_counter()
                    with Session(engine) as session:
                        outputs[variant] = run(session, variant)
                    timings[variant].append((perf_counter() - started) * 1000)
                    statements[variant].append(count)
            if outputs["selectin"] != outputs["join_scalar"] or not outputs["selectin"]["total"]:
                raise RuntimeError("The loader comparison returned inconsistent or empty results.")
    finally:
        event.remove(engine, "after_cursor_execute", count_statement)
    return {
        "runs_per_variant": repeats,
        "owners": len(owners),
        "variants": {
            name: {**latency_summary(samples), "sql_statements": sorted(set(statements[name]))}
            for name, samples in timings.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vectors", type=int, default=10_000)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    if not 100 <= args.vectors <= 50_000 or not 1 <= args.threads <= 24:
        parser.error("Use 100-50,000 disposable vectors and 1-24 client threads.")
    engine = create_database_engine()
    try:
        database = database_benchmark(engine)
        result = {
            "database": database,
            "pool": pool_benchmark(engine.url, args.threads),
            "vectors": vector_benchmark(engine, args.vectors),
            "experiment_loaders": compare_experiment_loaders(engine),
        }
        directory = Path(mkdtemp(prefix="database-", dir="reports/scalability"))
        (directory / "benchmark.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(directory)
    finally:
        engine.dispose()


if __name__ == "__main__":
    main()
