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

The smoke script reads credentials from `SMOKE_EMAIL` and `SMOKE_PASSWORD`. It prints the UUID of a successful training job. Pass that UUID with `--job-id` after a normal `docker compose restart api worker` to verify that its records survived. The vector smoke writes through the backend release image and reads through a separate process after restart.

```bash
docker compose --env-file .env.compose exec -T api python -m scripts.compose_smoke --vectors seed
docker compose --env-file .env.compose restart api worker
docker compose --env-file .env.compose up --wait
docker compose --env-file .env.compose exec -T worker python -m scripts.compose_smoke --vectors verify
```

`docker compose down` preserves named volumes. Keep volume deletion out of normal operation.

## Existing database and model assets

To use an external PostgreSQL 18 listener, set `DB_HOST`, `DB_PORT`, and the approved database credentials in `.env.compose`. Confirm the backup and extension installation before upgrading existing data. The [vector migration guide](vector_migration.md) covers existing Compose volumes and the isolated rehearsal database. Use the following service selection for an external database.

```bash
docker compose --env-file .env.compose build
docker compose --env-file .env.compose up -d --no-deps redis
docker compose --env-file .env.compose run --rm --no-deps migrate
docker compose --env-file .env.compose up -d --no-deps api worker dispatcher frontend
```

Point `OLLAMA_HOST` at the container-reachable Ollama address. Docker Desktop typically resolves `host.docker.internal`. The Ollama listener and host firewall must allow the intended container traffic. Keep it on a trusted interface. The base GPT-2 checkpoint is mounted read-only via `EVALARENA_BASE_CHECKPOINT`. Fine-tuned weights and the embedding model cache use named volumes. RAG vectors and durable memories use the PostgreSQL volume. An empty checkpoint directory allows the other workloads to run and leaves local fine-tuning unavailable.

The API runs Hugging Face models in offline mode. To populate the default RAG embedding cache online once, run the existing encoder in a disposable API container before indexing documents. In an offline environment, transfer the approved model cache into that named volume instead.

```bash
docker compose --env-file .env.compose run --rm --no-deps \
  -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 api \
  python -c 'from evalarena.evaluation.semantic_evaluator import SemanticEvaluator; SemanticEvaluator().load()'
```
