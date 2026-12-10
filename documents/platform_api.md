# Platform API

FastAPI serves the interactive contract at `/docs` and machine-readable schemas at `/openapi.json`. The dashboard uses the `/api/v1` routes through its same-origin proxy. API requests require `Authorization: Bearer <access token>` or `X-API-Key`. Authenticated writes are limited by role. Account management requires an interactive access token. Public endpoints include session entry points and minimal health checks.

## Background jobs

| Method and path | Input and result |
| --- | --- |
| `POST /api/v1/jobs` | Validates the workload configuration. Returns 202 and the job URL in `Location`. |
| `GET /api/v1/jobs` | Accepts `status`, `job_type`, `offset`, and `limit`. Returns the caller's visible jobs and `has_more`. |
| `GET /api/v1/jobs/{id}` | Returns status, progress, priority, attempts, timestamps, and linked record identifiers. |
| `GET /api/v1/jobs/{id}/result` | Returns the committed result when available. Returns 409 while the result is unavailable. |
| `POST /api/v1/jobs/{id}/cancel` | Cancels queued work immediately or records a running-job cancellation request. |

```json
{
  "job_type": "neural_training",
  "configuration": {"model_name": "RegularizedIrisNetwork", "epochs": 10},
  "priority": 5,
  "max_retries": 3
}
```

Supported job types are `classical_training`, `neural_training`, `llm_fine_tuning`, `rag_evaluation`, `agent_execution`, and `worker_health`. Their inputs use the existing workload schemas listed in [jobs.py](../evalarena/api/schemas/jobs.py). Priorities range from 0, the highest priority, to 9. An optional `Idempotency-Key` header scopes a request to the caller. Replay with the same configuration returns the existing job. Changing the request for an already used key returns 409.

## Accounts and security

Register where enabled with `POST /auth/register`, sign in with `POST /auth/login`, rotate context using `POST /auth/refresh`, and revoke the session through `POST /auth/logout`. These paths use the `/api/v1` prefix. Account profile, password, and API key resources live under `/api/v1/auth`. Administrative user access, registration policy, and audit events live under `/api/v1/admin`. A created API key is returned once. Logout and password changes revoke the corresponding credentials server-side.

## Laboratory data

| Paths relative to `/api/v1` | Purpose |
| --- | --- |
| `/models`, `/models/catalog`, `/models/{id}/versions` | Built-in estimators, registered models, and visible model versions |
| `/datasets`, `/datasets/{id}/versions` | Dataset discovery and validated metadata registration |
| `/experiments`, `/experiments/{id}`, `/experiments/{id}/metrics` | Experiment history, metadata, and measured results |
| `/experiments/{id}/training-runs`, `/experiments/{id}/benchmarks`, `/leaderboards` | Training history, benchmark measurements, and comparable outcomes |
| `/train/classical`, `/train/neural`, `/llm/fine-tune` | Existing synchronous training workflows |
| `/evaluate`, `/evaluate/optimization`, `/rag/query`, `/rag/evaluate` | Classification, cache benchmark, retrieval, and RAG evaluation |
| `/agents/run`, `/agent-runs`, `/agent-runs/{id}/tool-executions` | Agent execution and persisted traces |
| `/platform/overview`, `/platform/dashboard-status`, `/platform/metrics-summary` | Workspace counts and live operational summaries |

`401` indicates missing or invalid credentials. `403` indicates disallowed operations. Private resource lookups return `404` for unauthorized callers. `422` carries validated field errors without input echoes. `429` includes a retry interval. `503` indicates an unavailable dependency. HTTP responses carry `X-Request-ID` for support and tracing.
