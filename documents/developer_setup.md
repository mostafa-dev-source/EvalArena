# Developer setup

CI and the container image use Python 3.13. Use Node.js 22.16 or another compatible Node 22 release. Setup requires PostgreSQL 18 with the `vector` extension enabled by a database administrator, a local Redis broker, and a separate Redis logical database for authorization rate limits. Ollama and the local checkpoint are required only for the workloads that use them. See [database setup and legacy migration](vector_migration.md).

```bash
python -m pip install --no-deps --report torch-install.json \
  --index-url https://download.pytorch.org/whl/cpu 'torch>=2.4,<3'
python -m pip install -r requirements-runtime.txt -r requirements.txt -r requirements-quality.txt
python -m pip check
python -m alembic upgrade head
python -m alembic check
python -m scripts.create_admin engineer@example.test
```

Set `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` with the credentials of the intended database. Generate a random `AUTH_SIGNING_KEY` of at least 32 bytes and keep it out of Git. `REDIS_BROKER_URL` defaults to Redis database 0, `REDIS_RESULT_BACKEND` to database 1, and `AUTH_REDIS_URL` to database 2. `AUTH_COOKIE_SECURE=false` allows plain HTTP on a loopback development instance. Keep the default secure cookies for HTTPS. `OLLAMA_HOST` selects the existing local Ollama service. Keep application, worker, and dispatcher database and broker settings aligned.

In separate shells using the same settings, start these processes from the repository root.

```bash
python -m uvicorn evalarena.api.main:app --host 127.0.0.1 --port 8000 --no-access-log
python -m celery -A evalarena.jobs.celery_app:celery_app worker --pool=prefork --loglevel=INFO
python -m scripts.run_job_dispatcher
```

Use the prefork pool on Ubuntu. For a Windows-only local smoke check use `--pool=solo`. The solo pool serves one task at a time, and a busy worker may miss a control ping. Time limits and pool failure behavior should be verified with prefork.

```bash
cd frontend
npm ci
npm run dev
```

Open the reported Vite address. Vite proxies `/api` to the local FastAPI service. `EVALARENA_API_URL` changes the development proxy target.

## Tests and verification

```bash
python -m compileall -q evalarena alembic scripts tests
ruff check --select E9,F63,F7,F82 evalarena scripts tests alembic
python -m pytest -q -rs
```

Use a distinct database named `evalarena_*_test` on a loopback port other than 5433 and dedicated Redis services for integration. Enable pgvector, apply migrations, and point the worker at the same isolated database. RAG and durable memory regression tests use real PostgreSQL when `EVALARENA_POSTGRES_TESTS=1`.

```bash
python -m alembic upgrade head
python -m celery -A evalarena.jobs.celery_app:celery_app inspect ping --timeout=10
EVALARENA_POSTGRES_TESTS=1 EVALARENA_SECURITY_TESTS=1 EVALARENA_CELERY_TESTS=1 python -m pytest -q -rs
EVALARENA_LIVE_TESTS=1 python -m pytest -q -m ollama
```

On Windows, set the opt-in variables with PowerShell and use a dedicated workspace `--basetemp` if the standard temporary directory is inaccessible.

The Linux timeout tests need one dedicated prefork child, PostgreSQL and Redis fixtures, and a worker in the same PID namespace as pytest. Set `HEARTBEAT_INTERVAL_SECONDS=1`, `STALE_AFTER_SECONDS=5`, and `WORKER_CONCURRENCY=1` in the worker and test shells. The hard-time-limit test suspends that disposable child to simulate an unresponsive process. Use dedicated services and keep the dispatcher stopped during this test.

```bash
EVALARENA_POSTGRES_TESTS=1 EVALARENA_CELERY_TESTS=1 EVALARENA_PREFORK_TESTS=1 \
  python -m pytest -q tests/database/test_background_training_jobs.py tests/database/test_prefork_time_limits.py \
  tests/database/test_vector_memory_concurrency.py
```

Use a fresh environment for dependency verification so that the installer captures the CPU wheel in its report and the inventory reflects the intended environment.

```bash
python -m scripts.audit_dependencies inventory --torch-report torch-install.json .cache/python-audit
python -m scripts.audit_dependencies audit .cache/python-audit
```

```bash
cd frontend
npm run lint
npm test
npm run build
npx playwright install chromium
npm run test:e2e
```

The Playwright run uses an isolated running stack and an administrator or engineer account supplied as `SMOKE_EMAIL` and `SMOKE_PASSWORD`. `EVALARENA_DASHBOARD_URL` selects the stack and `CHROMIUM_PATH` can identify an existing Chromium executable. Avoid storing test accounts in production data or committing their credentials.
