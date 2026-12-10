# EvalArena engineering report for #063–#068

**Verification date** December 9, 2026.

## Executive summary

The repository now includes durable Celery jobs for all five assigned AI workloads, secured FastAPI routes, a React dashboard, a CPU-first Compose stack, a GitHub Actions pipeline, and operational telemetry. PostgreSQL, Redis, Celery, browser, and Ollama integrations were exercised on Windows. The follow-up located the existing Ubuntu WSL2 distribution and verified prefork, soft and hard time limits, and native monitoring services. Docker Engine, hosted CI, and outstanding ChromaDB advisories leave the 68/70 completion target unverified.

## Challenge status

| Challenge | Implemented and checked | Remaining verification |
| --- | --- | --- |
| #063 Background jobs | Durable job-row outbox, prioritized delivery, fenced claims, retries, recovery, job API, and all five real AI workloads. Ubuntu verified prefork, soft-timeout cleanup, and recovery following a hard timeout. | Complete |
| #064 API security | Argon2id, JWT access, rotating sessions, API keys, ownership, roles, administrator controls, Redis limits, bounded input, and audit events | Resolve the upstream ChromaDB findings before a production release |
| #065 Dashboard | React and TypeScript views use the secured API. Chromium exercised sign-in, health, training, loss history, experiment metrics, and mobile navigation | The browser smoke test exercises the main training journey. Other pages have API tests and compile and lint checks. |
| #066 Containerization | CPU backend, frontend, migration, worker, dispatcher, and monitoring configuration passed the standalone Compose parser | Build images, run the complete stack, and verify restart persistence under Docker Engine |
| #067 CI/CD | GitHub Actions workflow passed actionlint. The local equivalents exercised key checks. | Run the workflow on GitHub and resolve the failing Python audit gate |
| #068 Monitoring | Readiness, real counters and durations, scoped operational summaries, correlation IDs, and persisted trace parents. Native Ubuntu verified Prometheus scrapes, Grafana provisioning, and an external OpenTelemetry collector. | Start the monitoring profile inside the Docker stack |

## Architecture and engineering decisions

FastAPI and Celery share the existing AI services. PostgreSQL owns identities, model and dataset metadata, experiments, agent runs, and job state. Redis carries task deliveries and enforces API rate limits. React consumes the same-origin API. Prometheus scrapes measurements and Grafana displays them. See the [architecture](platform_architecture.md).

- The job row serves as a transactional outbox. Dispatch reservations avoid holding a database lock during network calls. A queued row survives an unavailable broker.
- Redis delivery is at least once. PostgreSQL attempt and delivery fencing protects commits. Transient errors receive bounded backoff only before an experiment or agent run is linked. Stale attempts with a linked record are finalized without replay.
- The existing persistence services assign and link experimental identities before training. Terminal job and experiment writes commit together. Filesystem checkpoints are separate and may require reconciliation after an interruption.
- Ownership is separate from roles. Public registration creates Viewers. An administrator provisions engineers and controls registration. Redis rate limits fail closed.
- The frontend uses authenticated polling for job progress. Loss plots and metrics are rendered from PostgreSQL results. Dataset registration stores metadata, and trainers use their registered server-side sources.
- Compose uses the CPU backend image for the API, worker, migration, and dispatcher. The job worker and API are independently runnable. The workflow prepares local archives and stops at deployment readiness.

## Actual verification

| Check | Result |
| --- | --- |
| Python regression with PostgreSQL, Redis security tests, Celery, and local Ollama enabled | **1,109 passed, 0 failed, 0 skipped** |
| Frontend unit tests | **4 passed** |
| Chromium integration | **1 passed** with real sign-in, job, experiment, and responsive navigation |
| Python compilation, scoped Ruff formatting and linting, supported mypy checks, and `pip check` | Passed |
| Frontend ESLint, TypeScript, Vite production build, and npm dependency audit | Passed. npm reported zero vulnerabilities. |
| Alembic | Fresh isolated PostgreSQL 18 upgrade and model/schema comparison passed at `7e2ef86938b1`. No migration was run on the user's application database. |
| Workflow, Compose, and monitoring definitions | actionlint, standalone `docker compose config`, and YAML/JSON parsing passed |
| Python dependency audit | Failed with five ChromaDB 1.5.9 advisory rows across four IDs. No fixed version was listed. |
| Ubuntu WSL2 follow-up | **36 passed, 0 failed, 0 skipped** with Ubuntu 26.04.1, Python 3.14.4, Celery prefork, isolated PostgreSQL 18 and Redis, and real API security checks |
| Ubuntu PostgreSQL compatibility follow-up | **10 passed, 0 failed, 0 skipped** for the existing PostgreSQL workflows |
| Windows follow-up regression | **1,077 passed, 0 failed, 34 skipped** with Ollama enabled. PostgreSQL and Celery opt-ins were left to the isolated Ubuntu runs. |
| Native Ubuntu restart | A completed job and its linked metrics remained available after restarting the API and worker against the same PostgreSQL cluster |
| Native Ubuntu monitoring | Prometheus 3.8.0 scraped real application and job metrics and loaded four rules. Grafana 12.4.2 provisioned the dashboard and queried Prometheus. OpenTelemetry Collector 0.166.0 received the matching parent API and child worker spans. |

### Live workload observations

The five workloads reached progress 100 in PostgreSQL through a real Redis broker and Celery worker. These observations describe individual runs and should not be used as capacity benchmarks.

| Workload | Verified record and measurement |
| --- | --- |
| Decision Tree | Experiment `6fad5fff-3279-4c87-be1c-2ff15de81b8d`, Iris test accuracy 100% for this split |
| Neural network | Experiment `6f459f8a-9aa2-447a-93b1-aaceb7c7ec3f`, three epochs with loss history and 30% test accuracy in this run |
| GPT-2 fine-tuning | Experiment `6392089b-c777-429e-9508-ccb3975940de`, one CPU epoch, validation loss improved by approximately 0.433. A fresh checkpoint was saved in the ignored checkpoint directory. |
| RAG evaluation | Experiment `0dc989af-6226-4370-bdc2-e464bd7d6fa1`, local judge completed in approximately 14.07 seconds and returned zero for faithfulness and relevance in this run |
| AI agent execution | Persisted run `2d14570d-d8ac-4bb6-8c62-3a0dd6b69418` with agent report and tool attempts |

In-process failure injection was used for retry classification and transaction rollback assertions. Real PostgreSQL exercised row locks, cancellation races, route ownership, Redis-backed throttling, token reuse, and readiness. A real isolated Celery process was stopped after claiming a job. Recovery rotated the delivery and a second attempt completed. Metrics scraping observed real PostgreSQL and Redis health, worker responses, job outcomes, and measured AI durations.

### Bugs discovered and fixed

- Submissions could remain stranded after publishing failed. Durable dispatch now tracks when publication can be retried.
- A late delivery from an older attempt could match the job identifier. Workers now also check the generation-specific Celery task ID.
- The original neural worker path was specialized. A shared attempt runner now serves classical training, neural training, fine-tuning, RAG evaluation, and agent execution without replacing their engines.
- Existing synchronous API regression fixtures had no account record when enforcing ownership. They now use signed credentials and an actual account for PostgreSQL-backed ownership tests.
- The existing npm resolver failed while constructing the peer graph. The frontend lockfile uses a repository-local npm setting verified with Node 22.
- An attempted OpenTelemetry upgrade conflicted with the installed gRPC exporter. The HTTP exporter and SDK were aligned with the existing 1.45.2 version and `pip check` passed.
- A prefork soft timeout could interrupt psycopg during a SQL call and leave a command in progress. The database layer now sends a bounded cancellation and discards the interrupted connection.
- A worker could hold a job row while PostgreSQL waited for catalog access. The job row is now locked only for the link after catalog registration. Registration and the link remain atomic. The hard-timeout test verifies recovery and completion by a replacement worker.

## Source inventory

### Created

| Area | Files and directories |
| --- | --- |
| Schema | `alembic/versions/eb3565e1bd90_add_reliable_job_dispatch.py`, `bc4667b2ca10_add_identity_and_ownership.py`, `a6b36667017c_add_job_trace_context.py`, `7e2ef86938b1_add_platform_settings.py` |
| API and application | `evalarena/api/access.py`, `security.py`, `security_context.py`, `schemas/jobs.py`, `routers/auth.py`, `routers/jobs.py`, `routers/platform.py`, `routers/monitoring.py`, `evalarena/database/models/auth.py`, `evalarena/telemetry.py` |
| Worker and commands | `evalarena/jobs/dispatch.py`, `evalarena/jobs/execution.py`, `scripts/run_job_dispatcher.py`, `scripts/create_admin.py`, `scripts/compose_smoke.py` |
| Browser | `frontend/index.html`, `package.json`, `package-lock.json`, `.npmrc`, `eslint.config.js`, `tsconfig.json`, `vite.config.ts`, `playwright.config.ts`, `e2e/training.spec.ts`, and `src/{main.tsx,api.ts,ui.tsx,workspace.tsx,labs.tsx,styles.css,api.test.ts}` |
| Containers and monitoring | `Dockerfile`, `.dockerignore`, `.gitattributes`, `compose.yaml`, `frontend/Dockerfile`, `frontend/.dockerignore`, `frontend/nginx.conf`, `deploy/env.example`, `deploy/init-postgres.sh`, and `deploy/monitoring/` |
| CI and verification | `.github/workflows/platform.yml`, `requirements-runtime.txt`, `requirements-quality.txt`, `pyproject.toml`, `tests/conftest.py`, `tests/database/test_job_dispatch.py`, `tests/database/test_platform_security.py` |
| Documentation | This report, `documents/implementation_progress.md`, `platform_architecture.md`, `platform_api.md`, `developer_setup.md`, `platform_user_guide.md`, `platform_security.md`, `containerization.md`, `platform_monitoring.md`, `production_study_guide.md`, and `handover_069_070.md` |

### Modified

- `README.md`, `.gitignore`, and `requirements-database.txt`.
- `evalarena/api/main.py`, `routers/{agents,evaluation,persistence,training}.py`, and `services/fine_tuning_service.py`.
- `evalarena/database/models/{__init__,agent_run,dataset,dataset_version,experiment,job,model,tool_execution}.py`, `repositories/{agent_repository,experiment_repository,job_repository}.py`, and `services/{agent_persistence_service,experiment_query_service,experiment_service}.py`.
- `evalarena/jobs/{celery_app,config,job_service}.py`, `evalarena/jobs/tasks/{health_tasks,training_tasks}.py`, and `tests/test_training_jobs.py`. Ruff also normalized formatting within the existing jobs package.
- `evalarena/agents/local_llm.py`, `evalarena/llm/fine_tuner.py`, and `evalarena/rag/{document_loader,generator}.py`.
- The follow-up updated `evalarena/database/connection.py`, `evalarena/jobs/execution.py`, `evalarena/jobs/tasks/training_tasks.py`, `compose.yaml`, `deploy/env.example`, and `.github/workflows/platform.yml`. It added `tests/database/test_prefork_time_limits.py` and refreshed the setup, monitoring, security, and progress guides.

The worktree already contained uncommitted #063 changes, review files, and a jobs migration. They were retained. All new work remains in the working tree, with no staged changes, commits, pushes, publication, or deployment.

## Startup and testing

Use the exact commands and environment variable list in [developer setup](developer_setup.md), the [container commands](containerization.md), and the [monitoring profile](platform_monitoring.md). [Security](platform_security.md) records authorization behavior, sensitive-data handling, and the dependency finding. The [API reference](platform_api.md) lists request paths and response semantics.

## Handover

[Challenges #069 and #070](handover_069_070.md) remain with the repository owner. The baseline, bottleneck candidates, observable metrics, release prerequisites, and learning objectives are documented there. No dedicated load testing or production deployment was performed.
