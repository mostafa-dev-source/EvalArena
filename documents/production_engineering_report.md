# EvalArena engineering report for #063–#068

## December 10, 2026 follow-up for #064 and #067

EvalArena moved embedded Chroma persistence into PostgreSQL. Revision `4ac7618b9d12` adds versioned collection metadata, document embeddings, and private agent-memory records. The RAG API still serves a shared knowledge base with administrator-only indexing. Durable memory uses owner, session, and agent predicates, with transaction locks for concurrent expiration, deduplication and capacity enforcement. Exact cosine search is the baseline. The Windows application database on port 5433 was outside the rehearsal.

The earlier ChromaDB 1.5.9 audit reported five findings across four advisories. The replacement production manifest removes the dependency. A dedicated export environment reads trusted legacy data from a scratch copy. The PyTorch audit now records the installed official CPU build and its provenance, looks up the matching public release, checks PyTorch advisories, and verifies coverage of every installed package. Review the [security report](platform_security.md) and [migration guide](vector_migration.md).

### Verification results

| Check | Command and result |
| --- | --- |
| Full Python regression | Ran `python -m pytest -q -rs` in WSL with PostgreSQL, Redis, Linux Celery prefork, security, and live Ollama enabled. **1,128 passed, 0 failed, 0 skipped** in 195.18 seconds. Two third-party `torchao` syntax warnings were reported. |
| Focused migration and Linux worker tests | Ran the vector import, vector memory concurrency, prefork timeout, and audit test files. **16 passed, 0 failed, 0 skipped**. Two real Celery children wrote to concurrent memory scopes. Timeout recovery and actual neural training completed. |
| Earlier Windows regression | **1,124 passed, 1 failed, 3 skipped**. Low available memory interrupted the real background training job. Three Linux-only prefork cases were skipped. The subsequent WSL run passed all four cases. |
| Database schema | Ran `python -m alembic upgrade 7e2ef86938b1`, `python -m alembic upgrade head`, and `python -m alembic check` on the isolated Docker PostgreSQL 18 database with pgvector 1.0.0. The database-owner role was non-superuser. Fresh Alembic upgrade and drift checks also passed on isolated native PostgreSQL 18 with the preinstalled extension. |
| Original RAG export | Ran `scripts.export_legacy_vectors` on a scratch copy of `vector_store`. Dry-run verified and rolled back three chunks. Committed import verified all three chunks, and a repeat reported three unchanged and zero new. The import also passed against the native test cluster. |
| Legacy memory fixture | Created and exported an actual Chroma store with two RAG chunks and one memory record. Dry-run, commit, and idempotent repeat passed with verified IDs, cosine probes, scope and lifecycle. An actual user memory store has yet to be validated. |
| Live AI models | Queried the imported RAG collection with the cached MiniLM encoder and local Qwen. The query retrieved one source at cosine 0.7631. An EmbeddingGemma-backed memory write, reopen, and query retrieved its original ID at cosine 0.7070. |
| Python audit | Ran `python -m scripts.audit_dependencies audit` against the isolated WSL inventory. The initial scan flagged `filelock` 4.2.4 and `setuptools` 78.1.0. After upgrading to 4.4.2 and 84.2.1, PyPI covered **152 installed packages with zero findings**, and GitHub and PyTorch vendor checks reported zero applicable findings. The official SHA-256 and 12,567 installed Torch wheel files matched. The inventory preserved `2.15.0+cpu` and audited `2.15.0`. ChromaDB was absent from this environment. |
| Frontend | Ran `npm ci`, `npm run lint`, `npm test`, `npm run build`, and `npm audit`. **Four unit tests passed**. ESLint, TypeScript, Vite and the npm audit all passed with zero npm vulnerabilities. |
| Quality and secret scanning | Scoped Ruff lint and formatting, compilation, and mypy across eight modules passed. Gitleaks scanned seven local Git commits and found no leaks. |

The live RAG request spent 0.923 seconds in application retrieval, including encoding, and 16.074 seconds in generation. These are single-run observations on three chunks.

### Docker and release status

The pinned PostgreSQL image was pulled and used for real migrations and retrieval. The application Docker build installed its Python dependencies and the frontend image build completed. Windows disk space ran down to about 190 MiB while Docker was exporting the backend image. Docker Desktop stopped responding, so final image export, Compose startup and restart, and the built-runtime audit remain release gates. The final workflow keeps those checks alongside the native and hosted results.

| Challenge | Status for this revision |
| --- | --- |
| #064 Security | Remediation verified on the local WSL environment with full package coverage and zero findings. The final built-image audit remains pending. |
| #067 CI/CD | Updated workflow and local equivalents exercised. The owner-pushed revision and passing hosted workflow remain pending. |
| #069 and #070 | Owner-led work. |

The conservative verified total is **65 of 70 challenges (92.9%)**. This uses the historical baseline through #062 plus #063, #065, and #068. The updated container stack (#066), image-level security gate (#064), and hosted workflow (#067) stay open in this count.

### Source inventory for the follow-up

| Area | Files |
| --- | --- |
| New schema and storage | `alembic/versions/4ac7618b9d12_add_vector_storage.py`, `evalarena/database/models/vector_store.py`, `evalarena/database/repositories/vector_repository.py`, `evalarena/database/migration/vector_importer.py`, `evalarena/rag/pgvector_retriever.py` |
| Updated application | `evalarena/database/models/__init__.py`, `evalarena/agents/memory.py`, `evalarena/agents/planning.py`, `evalarena/agents/team.py`, `evalarena/api/routers/rag.py`, `evalarena/api/services/rag_service.py`, `evalarena/benchmarking/agent_benchmark.py` |
| New commands and dependency manifests | `scripts/audit_dependencies.py`, `scripts/export_legacy_vectors.py`, `scripts/import_legacy_vectors.py`, `scripts/run_pgvector_rag.py`, `requirements-legacy-vector-export.txt` |
| Updated commands and dependency manifests | `scripts/compose_smoke.py`, `scripts/run_agent_demos.py`, `scripts/run_chroma_rag.py`, `requirements-agents.txt`, `requirements-database.txt` |
| Docker and workflow | `Dockerfile`, `compose.yaml`, `deploy/init-postgres.sh`, `.github/workflows/platform.yml` |
| New or migrated tests | `tests/test_pgvector_retriever.py`, `tests/test_dependency_audit.py`, `tests/database/test_vector_import.py`, `tests/database/test_vector_memory_concurrency.py`, `tests/fixtures/create_legacy_vector_fixture.py` |
| Updated tests | `tests/conftest.py`, `tests/database/test_platform_security.py`, `tests/test_agent_benchmark.py`, `tests/test_agent_demos.py`, `tests/test_agent_memory.py`, `tests/test_agent_team.py` |
| Removed or replaced | `evalarena/rag/chroma_retriever.py` was replaced by the PostgreSQL retriever. `tests/test_chroma_retriever.py` was migrated to `tests/test_pgvector_retriever.py` with the retrieval assertions retained. |
| Documentation | `README.md`, `documents/ai_agent_engineering_and_testing.md`, `documents/containerization.md`, `documents/developer_setup.md`, `documents/handover_069_070.md`, `documents/implementation_progress.md`, `documents/platform_architecture.md`, `documents/platform_security.md`, `documents/production_engineering_report.md`, `documents/production_study_guide.md`, `documents/vector_migration.md` |

### Hosted verification

The working changes require an owner-pushed revision before GitHub Actions can exercise them. Review the diff, then run the following from the repository root. This creates a topic branch and triggers the existing push workflow.

```bash
git status --short
git diff
git switch -c vector-storage-ci
git add -A
git -c core.whitespace=cr-at-eol diff --cached --check
git commit -m "Migrate vector storage to pgvector and verify dependency audits"
git push -u origin vector-storage-ci
```

Open the [EvalArena GitHub Actions workflow](https://github.com/mostafa-dev-source/EvalArena/actions/workflows/platform.yml) and check all jobs and the two Python audit artifacts. Hosted CI verification ends at passing build, test and audit gates. The owner-led [#069 and #070 handover](handover_069_070.md) covers later work.

## December 9, 2026 historical baseline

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
