# Owner handover for Challenges #069 and #070

## #069 Scalability and load testing

Use the [scalability report](scalability_report.md) for verified results and the [study guide](scalability_study_guide.md) for the benchmark commands and interpretation. The original checkpoint evidence is in [reports/scalability](../reports/scalability/).

The baseline stack has a CPU worker pool, one API process per local container, a polling dispatcher, PostgreSQL connection pools, and Redis priority queues. [Job configuration](../evalarena/jobs/config.py) defines worker concurrency, task time limits, heartbeat cadence, and the stale-attempt threshold. Existing concurrency controls include Redis prefetch limits, PostgreSQL row locks, and attempt fencing. Redis rate limits expensive API flows, and server-managed RAG indexing enforces input-size limits.

Start with the [architecture](platform_architecture.md) and [metrics catalog](platform_monitoring.md). Measure representative classical and neural training alongside RAG and LLM work because they use different resources. The checkpoint load and PyTorch CPU threads, local Ollama, database pools, dispatcher polling, and epoch-by-epoch writes are likely bottleneck candidates. Use request histograms, running job counts, elapsed jobs, queue depth, and worker heartbeats to find the limiting component. Add hardware capacity and storage measurements in the environment you choose.

PostgreSQL now also serves exact cosine searches for RAG and durable agent memory. Measure candidate counts, vector dimensions, JSON filters, and write contention within a single agent scope before considering approximate indexing. Exact search is the reference for recall comparisons. See [vector storage](vector_migration.md).

The learning outcomes are to define representative workloads, collect and interpret latency and queue measurements, reason about failure behavior under concurrency, and tune from evidence. Build the dedicated load test and scalability changes in this challenge.

## #070 Final production deployment

The [Compose stack](../compose.yaml) documents application, worker, dispatcher, database, Redis, migration, proxy, and monitoring responsibilities. [The workflow](../.github/workflows/platform.yml) checks code, runs tests against real services, audits the built runtime, and prepares local archives. Verify the hosted pipeline and review the [engineering report](production_engineering_report.md) before publishing build artifacts.

Choose infrastructure and a deployment strategy, manage secrets outside source control, configure HTTPS and proxy trust, define data retention and backup restoration, and scope private networks and dashboards. Pin approved image digests and verify migration and restart behavior on the selected platform. Add trace storage, alert routing, on-call procedures, and a rollback path. Verify browser security settings and the behavior of PostgreSQL, Redis, Ollama, and checkpoint storage in the deployed environment.

Rehearse the administrator's pgvector setup, backup restore and legacy import against a copy of the intended database. Use the application role for Alembic, keep the PostgreSQL endpoint private, and pre-seed the approved embedding model cache for offline RAG. See [backup and rollback](vector_migration.md#backup-rollback-and-limits).

The owner-led learning objectives include TLS termination, secret lifecycle, least-privilege networking, operating migrations, observing live production workloads, and rehearsing incident response.
