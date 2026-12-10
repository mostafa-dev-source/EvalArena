# Owner handover for Challenges #069 and #070

## #069 Scalability and load testing

The baseline stack has a CPU worker pool, one API process per local container, a polling dispatcher, PostgreSQL connection pools, and Redis priority queues. [Job configuration](../evalarena/jobs/config.py) defines worker concurrency, task time limits, heartbeat cadence, and the stale-attempt threshold. Existing concurrency controls include Redis prefetch limits, PostgreSQL row locks, and attempt fencing. Redis rate limits expensive API flows, and server-managed RAG indexing enforces input-size limits.

Start with the [architecture](platform_architecture.md) and [metrics catalog](platform_monitoring.md). Measure representative classical and neural training alongside RAG and LLM work because they use different resources. The checkpoint load and PyTorch CPU threads, local Ollama, database pools, dispatcher polling, and epoch-by-epoch writes are likely bottleneck candidates. Use request histograms, running job counts, elapsed jobs, queue depth, and worker heartbeats to find the limiting component. Add hardware capacity and storage measurements in the environment you choose.

The learning outcomes are to define representative workloads, collect and interpret latency and queue measurements, reason about failure behavior under concurrency, and tune from evidence. Build the dedicated load test and scalability changes in this challenge.

## #070 Final production deployment

The [Compose stack](../compose.yaml) documents application, worker, dispatcher, database, Redis, migration, proxy, and monitoring responsibilities. [The workflow](../.github/workflows/platform.yml) checks code, runs tests against real services, builds local container images, and prepares local archives. Resolve dependency findings and verify the pipeline on the repository's runner before publishing build artifacts.

Choose infrastructure and a deployment strategy, manage secrets outside source control, configure HTTPS and proxy trust, define data retention and backup restoration, and scope private networks and dashboards. Pin approved image digests and verify migration and restart behavior on the selected platform. Add trace storage, alert routing, on-call procedures, and a rollback path. Verify browser security settings and the behavior of PostgreSQL, Redis, Ollama, and checkpoint storage in the deployed environment.

The owner-led learning objectives include TLS termination, secret lifecycle, least-privilege networking, operating migrations, observing live production workloads, and rehearsing incident response.
