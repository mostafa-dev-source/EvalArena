# Private deployment rehearsal for Challenge 070

Keep the private SSM tunnel and loopback dashboard. The candidate protocols are experimental. No public endpoint, TLS termination, hosted CI success or production approval is implied. Run on a disposable staging clone first. The following commands assume Bash at the repository root and a protected, operator-supplied environment file. Do not replace the AWS Compose file. Compare its shared cache, host mapping, project name, checkpoint path and service overrides before merging changes in a separate release directory.

## Local validation

Use the existing Python environment with the project requirements and installed CPU Torch. Set the three offline variables below and run Ollama locally with the approved model. Use unused output paths. The semantic matrix runs serially. Model startup and sample sizes are recorded.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
python -m pip check
python -m compileall -q evalarena scripts tests alembic
ruff check --select E9,F63,F7,F82 evalarena scripts tests alembic
python -m scripts.benchmark_evaluation --split dev --out outputs/rehearsal
python -m scripts.benchmark_evaluation --split held --out outputs/rehearsal
python -m scripts.profile_evaluation --out outputs/rehearsal/profile.json
python -m scripts.benchmark_retrieval --out outputs/rehearsal/retrieval.json
bash deploy/test-evaluation.sh
(cd frontend && npm run lint && npm test && npm run build)
```

The Linux integration runner needs an unprivileged account, PostgreSQL 18 with vector, Redis, a project virtual environment and free loopback ports 56472 and 56473. It creates new services in a private temporary directory, upgrades only its new database, runs a dedicated prefork worker, interrupts its test child, checks dump restoration and restarts, then stops the temporary services. Keep the printed private directory protected. It includes test credentials, data and logs. It never needs the original database.

For the local live smoke use a separate fresh PostgreSQL fixture on 127.0.0.1 port 56470 named evalarena_070_test, application user runner, DB_PASSWORD from its private fixture, Alembic revision 7e2ef86938b1 or newer and the local base checkpoint. Run `DB_HOST=127.0.0.1 DB_PORT=56470 DB_NAME=evalarena_070_test DB_USER=runner OLLAMA_HOST=http://127.0.0.1:11434 HF_HUB_OFFLINE=1 python -m scripts.smoke_evaluation`. It writes new checkpoints under outputs and runs a task in-process. Queue transit is tested separately.

## Image preparation and model cache

Use separate protected values for DB_PASSWORD, POSTGRES_ADMIN_PASSWORD, REDIS_PASSWORD, AUTH_SIGNING_KEY and GRAFANA_PASSWORD. Supply DB_NAME, DB_USER, OLLAMA_HOST and EVALARENA_BASE_CHECKPOINT explicitly for the target. The template is [deploy/env.example](../deploy/env.example). Keep AUTH_REGISTRATION_ENABLED false, restrict origins and set secure cookies when HTTPS is available. Keep credentials out of commands, rendered configuration, logs, screenshots and archives. Use the original Compose project name only for an approved update. On staging choose separate volumes, unused ports and a distinct project name.

```bash
set -euo pipefail
umask 077
export COMPOSE_PROJECT_NAME=evalarena070stage
export DASHBOARD_PORT=18080
export RELEASE_TAG=$(date -u +%Y%m%dT%H%M%SZ)
export EVALARENA_BACKEND_IMAGE=evalarena-backend:stage-$RELEASE_TAG
export EVALARENA_FRONTEND_IMAGE=evalarena-dashboard:stage-$RELEASE_TAG
export RAG_JOB_PROTOCOL=legacy-guarded-v1
export NLI_REVISION=b95119ce93d3e065de6214e38cd4a97b0f2f2c6d
export EMBEDDING_REVISION=1110a243fdf4706b3f48f1d95db1a4f5529b4d41
# Use a separate, protected staging environment file.
: "${STAGING_ENV_FILE:?Set the protected staging environment file}"
dc() {
  docker compose \
    --env-file "$STAGING_ENV_FILE" \
    -f compose.yaml \
    -f deploy/limits-070.yaml \
    -p "$COMPOSE_PROJECT_NAME" "$@"
}
dc --profile monitoring config --quiet
df -h /
docker system df
dc config --images
dc build api frontend
dc run --rm --no-deps api python -m pip check
```

The repository uses mutable local image tags. Build on an isolated builder. On an upgrade capture the running images before building or loading any replacement, as described below. Record approved base, Redis, frontend, telemetry and application digests and the installed packages from the build. The database image already has a digest. Check the actual Qwen digest via `curl -fsS http://127.0.0.1:11434/api/tags` against the measured manifest. Do not rely on the tag alone. Existing cached snapshots can be reused. First try both offline checks below. When a snapshot is missing and network access has been approved, initialize the shared volume once as the image user with the two pinned revisions.

```bash
dc run --rm --no-deps -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 api python -c 'from evalarena.evaluation.semantic_evaluator import SemanticEvaluator as E; from evalarena.evaluation.hallucination_detector import HallucinationDetector as N; E().load(); N().load()'
for service in api worker
do
  dc run --rm --no-deps "$service" python -c 'import os; from evalarena.evaluation.semantic_evaluator import SemanticEvaluator as E; from evalarena.evaluation.hallucination_detector import HallucinationDetector as N; assert os.geteuid()==10001 and os.access("/app/model-cache",os.R_OK|os.W_OK|os.X_OK); assert E().load().is_loaded() and N().load().is_loaded()'
done
```

Compare the named mount and snapshot IDs from both services. If ownership differs, stop and inspect the mount on the clone. Do not recursively change an existing volume or clear a cache. Simulate cache loss only with a fresh staging project. Keep approved snapshots available for recovery. Dockerfile sets UID 10001, HF_HOME, offline flags and two OMP threads. The worker defaults to one child with prefetch one. Avoid simultaneous cold model loads, benchmarks and training on the 8 GB host.

Ollama is host-managed. Check `systemctl status docker ollama --no-pager` and `systemctl show ollama -p After -p Wants`. Confirm the configured private bridge exists before Ollama binds. If a startup race is reproduced, review a systemd dependency on Docker and network-online and verify bridge readiness at startup. Do not expose 11434 publicly. Check reachability from both service containers after boot and after Docker restarts.

## Staging release and validation

No schema change is introduced. Compose runs the existing migrate service on a fresh stack. Use this command only on the disposable stage.

```bash
dc up -d --wait --wait-timeout 300
dc ps
dc exec -T api python -m alembic current
dc exec -T api python -m alembic check
dc exec -T api python -c 'from urllib.request import urlopen; print(urlopen("http://127.0.0.1:8000/health/ready",timeout=5).status)'
for service in api worker
do
  dc exec -T "$service" python -c 'import os,requests; requests.get(os.environ["OLLAMA_HOST"].rstrip("/")+"/api/tags",timeout=5).raise_for_status()'
done
dc exec -T worker python -m celery -A evalarena.jobs.celery_app:celery_app inspect ping --timeout=5
dc --profile monitoring up -d --no-deps prometheus grafana
dc exec -T prometheus promtool check rules /etc/prometheus/alert-rules.yml
```

Use a staging account supplied in SMOKE_EMAIL and SMOKE_PASSWORD, with an isolated admin bootstrap as in the repository CI workflow. Run `python -m scripts.compose_smoke --base-url http://127.0.0.1:18080` and repeat with `--job-id "$job_id"` for the retained test job. Run `dc exec -T api python -m scripts.compose_smoke --vectors seed` only on the fresh stage. Verify with `dc exec -T worker python -m scripts.compose_smoke --vectors verify`. From the host with the audit environment, run the existing runtime checks.

```bash
dc exec -T api python -m scripts.audit_dependencies inventory --torch-report /opt/evalarena/torch-install.json /tmp/runtime-audit
dc cp api:/tmp/runtime-audit outputs/runtime-audit
python -m scripts.audit_dependencies audit outputs/runtime-audit
```

Use the dashboard as engineer, viewer and a second unrelated user. Exercise generation, a live agent tool call, one-epoch fine-tuning with a fresh output, reload, retrieval with missing and invalid citations, and synchronous and queued RAG scoring. Submit the same job twice with an idempotency key and verify one experiment, progress, cancellation, retry limits and no stale completion. Verify the six saved metrics, protocol, scoped access and sanitized failure responses. Test all five worker protocols only in staging by exporting RAG_JOB_PROTOCOL as legacy-guarded-v1, full-v2, selective-v2, nli-v3 or adaptive-v3 and running `dc up -d --no-deps --force-recreate worker` between drained batches. Verify scores from identical inputs. Keep the default unchanged.

On the clone, restart one dependency at a time with `dc restart redis`, `dc restart db` and `dc restart worker`, rechecking readiness, durable queues, progress and existing test data after each. Validate service scrape, trace correlation, queue-without-worker, dependency, high HTTP error and missing scrape alerts including recovery and delivery to an approved test contact. Record CPU, disk, peak RSS, queue delay, P95, timeout and cancellation behavior during one workload at a time, then mixed load. Confirm the monitoring profile fits. Review retention, sign-in limits, proxy trust, secret rotation, TLS plan and backup access. Capture sign-off before any production change.

## Backup, approved update and rollback

Do not reuse the staging dc function or staging environment
variables for production. Open a fresh shell and configure
the verified production project, protected environment file,
Compose files and approved image tags before proceeding.


On the actual private host choose the verified existing project name and Compose file. Verify `dc ps` lists the expected original stack. Keep the previous configuration in a separate access-controlled release directory. Drain jobs, pause new submissions and the dispatcher, and keep an encrypted copy of the PostgreSQL dump, Redis persistence, base and fine-tuned checkpoints, model manifests and release artifacts off the instance. Do not start a database migration for this change.

```bash
release=$(date -u +%Y%m%dT%H%M%SZ)
docker image tag "$(docker inspect -f '{{.Image}}' "$(dc ps -q api)")" "evalarena-backend:rollback-$release"
docker image tag "$(docker inspect -f '{{.Image}}' "$(dc ps -q frontend)")" "evalarena-dashboard:rollback-$release"
dc exec -T db sh -c 'pg_dump -Fc -U "$POSTGRES_USER" "$POSTGRES_DB"' > "db-$release.dump"
test -s "db-$release.dump"
dc exec -T db pg_restore --list < "db-$release.dump" > "db-$release.inventory"
sha256sum "db-$release.dump" > "db-$release.sha256"
```

Restore the dump into an empty, separate staging database with matching roles and pgvector and verify representative owners, metric values, job attempts and checkpoint references before authorizing cutover. Use `pg_restore --exit-on-error -d evalarena_restore_test "db-$release.dump"` with PGHOST, PGPORT and PGUSER set to the isolated restore target. Confirm free space before storing local archives. Never restore over the original cluster.

After approval and verified image import, run `dc up -d --no-deps --no-build --force-recreate api worker dispatcher frontend` with the reviewed release configuration and previously confirmed project name. Repeat health and private SSM checks. On regression, pause writes, preserve failed job evidence, drain workers, return to the previous release directory and environment, then run the following commands using the captured release value.

```bash
docker image tag "evalarena-backend:rollback-$release" evalarena-backend:local
docker image tag "evalarena-dashboard:rollback-$release" evalarena-dashboard:local
dc up -d --no-deps --no-build --force-recreate api worker dispatcher frontend
dc ps
```

Verify health, queue ownership, experiment reads and smoke results before reopening. No volume removal, checkpoint deletion or schema downgrade is part of this rollback.


## Resource limits and release safeguards

Use deploy/limits-070.yaml during isolated staging.
Measure actual host memory, CPU and disk usage before
approving deployment on the 8 GiB AWS instance.

Container memory limits do not include host-managed Ollama
or operating system memory.

Use unique image tags and isolated staging credentials.
Keep legacy-guarded-v1 as the default protocol.
Adaptive-v3 remains experimental.

Local staging evidence does not constitute AWS production
approval.
