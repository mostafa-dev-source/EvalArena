# AI engineering study guide for #063–#068

## #063 Background jobs and transactions

Redis holds messages for Celery. Celery workers take those messages and run Python tasks away from the HTTP request. PostgreSQL holds the job itself, its status, and its results. A web request can therefore return immediately while a model trains.

An outbox is a database record of work that still needs publication. EvalArena uses its job row as the outbox. A dispatcher publishes it and retries if the broker is unavailable. The idempotency key prevents a repeated submission from creating a second job. The delivery identifier and execution attempt prevent outdated messages or writes. The worker heartbeat shows that a claimed job is active. As attempts increase, exponential backoff spaces retries apart.

Read [dispatch.py](../evalarena/jobs/dispatch.py), [execution.py](../evalarena/jobs/execution.py), and [job_repository.py](../evalarena/database/repositories/job_repository.py). When a job is queued, check the dispatcher, Redis connection, and worker response. For a stale claim, inspect the attempt and linked experiment before considering a rerun. A database transaction groups operations that must succeed together. EvalArena closes its claim transaction before training and groups the final experiment and job writes together.

**Interview question** What happens if the dispatcher publishes a message and stops before recording confirmation? A later dispatch can send it again. The row lock and matching delivery ID make the extra message safe.

## #064 Authentication and authorization

Authentication establishes who is calling an API. Authorization decides what that identity may do. RBAC gives each role a set of capabilities. Ownership further restricts access to a particular user's records. Argon2id protects stored password hashes. A JWT provides a signed access credential. A rotating refresh token renews the browser session and lets the server detect reuse. An API key supports scripts and is shown once when created. A Redis rate limit caps calls over a time window.

Read [security.py](../evalarena/api/security.py), [access.py](../evalarena/api/access.py), and [the account routes](../evalarena/api/routers/auth.py). For a 401, check expiry, revocation, the active account, and whether the client sent the intended credential. For a 403, check the role and operation. Check the resource owner on a 404. A 429 means the configured window is full. Keep credentials out of debug output and treat model prompts and tool arguments as untrusted.

**Interview question** Why look up the refresh family when a JWT is already signed? A valid signature proves how the token was issued. The family lookup also checks whether the session has since been revoked.

## #065 React and TypeScript

React renders the same view when its state changes. TypeScript checks the shapes the frontend expects for jobs, experiments, and sessions. API polling keeps progress current. The dashboard uses loading, empty, and error states to distinguish incomplete requests from completed requests with no records. The loss chart reads the actual training and validation history.

Read [api.ts](../frontend/src/api.ts), [workspace.tsx](../frontend/src/workspace.tsx), and [training.spec.ts](../frontend/e2e/training.spec.ts). When a view looks empty, inspect the HTTP status and returned page before changing the chart. An expired session should refresh once across pending calls. The browser keeps access tokens in memory while the refresh secret is in an HttpOnly cookie.

**Interview question** Why does the dashboard poll job status? The database already stores authoritative progress, and polling keeps browser recovery and HTTP deployment simple. The polling interval is a choice to revisit after measuring workload and user needs.

## #066 Docker and networking

A Docker image packages an application and its dependencies. A container runs that image. Compose connects related containers and manages their startup dependencies. Service names such as `api` and `redis` resolve inside the Compose network. A volume keeps state after a container restarts. A health check tells Compose whether an expected operation works.

Read [Dockerfile](../Dockerfile), [compose.yaml](../compose.yaml), and [Nginx configuration](../frontend/nginx.conf). If the app starts before the schema exists, inspect the migration service. If the worker cannot reach Ollama, test the host address from the worker's network. Use CPU wheels on hardware without CUDA and mount model checkpoints read-only where possible.

**Interview question** Which data survives rebuilding the images? PostgreSQL retains training records, RAG vectors, and durable agent memory. Redis data, checkpoints and the model cache have their own volumes. Application code and dependencies come from the rebuilt images.

## #067 CI/CD

Continuous integration turns style, migration, test, and build checks into repeatable commands. GitHub Actions provides the runners and workflow triggers. A deployment-readiness pipeline can build, verify, and package images in CI. EvalArena leaves distribution and deployment to a later authorized step.

Read [platform.yml](../.github/workflows/platform.yml) and [compose_smoke.py](../scripts/compose_smoke.py). Check a failing job's first command and reproduce it locally where possible. Database and browser tests need disposable credentials and separate test data. A dependency scanner can fail even when functional tests pass. Fix or explicitly assess the advisory before release.

The PyTorch CPU wheel carries a local version suffix. CI verifies its installer evidence before using the public release identifier for advisory lookup. PostgreSQL smoke tests apply Alembic migrations with the application role after an administrator prepares pgvector. The RAG and agent suites compare results against exact cosine search and exercise process-safe writes. See the [vector migration guide](vector_migration.md) and [security report](platform_security.md).

**Interview question** Why run against real PostgreSQL and Redis in CI? SQL constraints, transactions, broker delivery, and authentication rate limits depend on behavior that a mock cannot prove.

## #068 Observability

Metrics are numeric measurements across many requests. Prometheus scrapes and stores them, and Grafana plots them. Logs describe individual events. Structured JSON helps filter by request, job, or experiment. OpenTelemetry spans record timed operations and link them into a trace. EvalArena persists the initiating trace context with each job so the worker can continue the same trace.

Read [telemetry.py](../evalarena/telemetry.py), [monitoring.py](../evalarena/api/routers/monitoring.py), and [alert-rules.yaml](../deploy/monitoring/alert-rules.yaml). When requests slow down, inspect the latency histogram, queue depth, worker responses, and job heartbeat. When telemetry is missing, check scrape connectivity, readiness, the collector endpoint, and service labels. Keep prompts and private identifiers out of metric labels.

**Interview question** Why should job IDs appear in logs but not Prometheus labels? Logs can find a specific job. A metric label for every job creates a new time series per job and can make monitoring more costly and unreliable.
