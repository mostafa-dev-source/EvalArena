# Docker and Compose

The backend image uses CPU PyTorch with a shared API, worker, dispatcher, and migration image. The frontend builds with Node and serves the dashboard through an unprivileged Nginx image. Application containers run as a regular user. Compose publishes the dashboard and optional Grafana interface on loopback. PostgreSQL, Redis, and Prometheus communicate over the Compose network.

Create an ignored environment file using [the template](../deploy/env.example). Generate independent, random hexadecimal values for `DB_PASSWORD`, `POSTGRES_ADMIN_PASSWORD`, `REDIS_PASSWORD`, `AUTH_SIGNING_KEY`, and `GRAFANA_PASSWORD`. Use a long hex value for Redis because the password is placed in Redis connection URLs. PostgreSQL initializes an application owner role with database-local privileges. Its administrative password stays in the database service.

```bash
cp deploy/env.example .env.compose
# Fill the secret fields in the ignored file before continuing.
docker compose --env-file .env.compose config --quiet
docker compose --env-file .env.compose up --build --wait
docker compose --env-file .env.compose exec api python -m scripts.create_admin engineer@example.test
```

Open `http://127.0.0.1:8080`. The migrations run before API and Celery startup. To inspect revision status or exercise the smoke test, run these commands from the repository root.

```bash
docker compose --env-file .env.compose exec api python -m alembic current
docker compose --env-file .env.compose exec api python -m alembic check
python -m scripts.compose_smoke
```

The smoke script reads credentials from `SMOKE_EMAIL` and `SMOKE_PASSWORD`. It prints the UUID of a successful training job. Pass that UUID with `--job-id` after a normal `docker compose restart api worker` to verify that its records survived. `docker compose down` preserves named volumes. Keep volume deletion out of normal operation.

## Existing database and model assets

To use the existing Windows PostgreSQL listener, set `DB_HOST=host.docker.internal`, `DB_PORT=5433`, and the existing database name, user, and password in `.env.compose`. Confirm connectivity and run a backup before upgrading existing data. Use an approved application role with schema migration permissions. Start only the services you want so no local database is initialized.

```bash
docker compose --env-file .env.compose build
docker compose --env-file .env.compose up -d --no-deps redis
docker compose --env-file .env.compose run --rm --no-deps migrate
docker compose --env-file .env.compose up -d --no-deps api worker dispatcher frontend
```

Point `OLLAMA_HOST` at the container-reachable Ollama address. Docker Desktop typically resolves `host.docker.internal`. The Ollama listener and host firewall must allow the intended container traffic. Keep it on a trusted interface. The base GPT-2 checkpoint is mounted read-only via `EVALARENA_BASE_CHECKPOINT`. Fine-tuned weights and the Chroma vector store use named volumes. An empty checkpoint directory allows the other workloads to run and leaves local fine-tuning unavailable.

The portable Compose CLI parsed the complete configuration. An isolated Ubuntu WSL2 run also verified that a completed job and its linked metrics remained available after restarting the native API and prefork worker against the same PostgreSQL cluster. Docker image builds, full Compose startup, and container-volume restart persistence require a running Docker Engine.
