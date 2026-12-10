# Production engineering progress

## Current state

The implementation pass through #068 and the technical audit are complete. The local stack was verified on Windows and the existing Ubuntu WSL2 distribution. Docker runtime verification, hosted CI, and dependency remediation remain outstanding. See the [engineering report](production_engineering_report.md) for the source inventory and actual results.

| Challenge | Implemented requirements | Pending requirements or verification |
| --- | --- | --- |
| #063 | Durable dispatcher and retry scheduling, persistent API, five real AI workloads, attempt fencing, heartbeat, cooperative cancellation, and interrupted execution recovery. Ubuntu prefork, both timeout limits, and the recovered retry passed. | Complete |
| #064 | Sign-in and rotation, account administration, API keys, ownership, role enforcement, rate limits, audit records, and input limits | Resolve the open upstream ChromaDB findings for a production release |
| #065 | Dashboard wired to the secured API and verified through a real desktop and mobile browser workflow | Extend browser journey coverage as the supported workflow set expands |
| #066 | CPU Compose stack, migration entry point, service health checks, external PostgreSQL and Ollama configuration, and smoke commands | Docker image and container runtime verification |
| #067 | GitHub workflow and local quality checks, service integration, security scanning, and deployment archive preparation | Hosted runner execution and a clean dependency audit |
| #068 | Live health and Prometheus metrics, stored trace context, structured logs, dashboard provisioning and alert rules. Native Ubuntu verified Prometheus, Grafana, and an external OTLP collector together. | Start the monitoring profile under Docker alongside the rest of the Compose stack |

## Decisions and test evidence

The job row is the durable outbox, and workers reuse the existing AI services. A linked job and its experiment or run finish in a shared PostgreSQL transaction. The dashboard uses polling with server-side resource authorization. The original full Python run passed 1,109 tests. The follow-up Windows run passed 1,077 tests with 34 service opt-ins skipped. Ubuntu passed 36 focused tests with real PostgreSQL, Redis, Celery prefork, and API security, plus all 10 existing PostgreSQL compatibility tests. A soft timeout now discards an interrupted database connection after attempting to cancel its query. Experiment registration acquires the job row only when linking the experiment, so a hard timeout during catalog contention can be recovered. The replacement worker finished the second attempt. Frontend unit tests, Chromium, schema checks, Compose configuration, and actionlint passed. The repository worktree remains uncommitted.

## Known limitations and blockers

Ubuntu WSL2 is registered under the Windows user account. Neither environment has an available Docker Engine. The Python audit reports ChromaDB findings and the follow-up found no patched stable release. A local checkpoint can survive a failed SQL commit and require manual reconciliation. One Windows solo worker may miss a remote control ping while busy.

## Next actions

Run the Compose smoke workflow on a machine with Docker Engine and execute the hosted GitHub workflow after the repository owner authorizes publication of the revision. Re-run the dependency audit after a verified upstream ChromaDB fix. The owner starts the remaining exercises from the [#069 and #070 handover](handover_069_070.md).
