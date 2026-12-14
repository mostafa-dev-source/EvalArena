#!/usr/bin/env bash
# Rehearse database, Redis and worker recovery on fresh, loopback-only Linux services.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
if [[ -x "$HOME/.venvs/evalarena/bin/python" ]]; then
    export PATH="$HOME/.venvs/evalarena/bin:$PATH"
fi
export PATH="/usr/lib/postgresql/18/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2
export EVALARENA_POSTGRES_TESTS=1 EVALARENA_SECURITY_TESTS=1 EVALARENA_CELERY_TESTS=1 EVALARENA_PREFORK_TESTS=1
export WORKER_CONCURRENCY=1 HEARTBEAT_INTERVAL_SECONDS=1 STALE_AFTER_SECONDS=5
export DB_HOST=127.0.0.1 DB_PORT=56472 DB_USER=runner DB_NAME=evalarena_070_test
export RAG_JOB_PROTOCOL=legacy-guarded-v1 PYTHONDONTWRITEBYTECODE=1
export OLLAMA_HOST=http://127.0.0.1:56479
root=$(mktemp -d /tmp/evalarena-test.XXXXXXXX)
echo "Private test directory $root"
export DB_PASSWORD=$(openssl rand -hex 24)
export PGPASSWORD=$(openssl rand -hex 24)
export REDISCLI_AUTH=$(openssl rand -hex 24)
export REDIS_BROKER_URL="redis://:$REDISCLI_AUTH@127.0.0.1:56473/0"
export REDIS_RESULT_BACKEND="redis://:$REDISCLI_AUTH@127.0.0.1:56473/1"
export AUTH_REDIS_URL="redis://:$REDISCLI_AUTH@127.0.0.1:56473/2"
export PGHOST=$DB_HOST PGPORT=$DB_PORT PGUSER=bootstrap PGDATABASE=$DB_NAME
unset PGSERVICE PGOPTIONS
cleanup() {
    if [[ -n "$worker" ]]; then kill -TERM "$worker" 2>/dev/null || true; wait "$worker" || true; fi
    if [[ -n "$redis_pid" ]]; then kill -TERM "$redis_pid" 2>/dev/null || true; wait "$redis_pid" || true; fi
    if [[ -f "$root/data/postmaster.pid" ]]; then pg_ctl -D "$root/data" -m fast -w stop; fi
}
worker="" redis_pid=""
trap cleanup EXIT
printf '%s\n' "$PGPASSWORD" > "$root/pw"
initdb --no-sync -U bootstrap -A scram-sha-256 --pwfile="$root/pw" -D "$root/data" > "$root/init.log"
pg_ctl -D "$root/data" -o "-k $root -p $PGPORT -h 127.0.0.1 -c shared_buffers=32MB" -l "$root/postgres.log" -w start
createdb --maintenance-db=postgres "$DB_NAME"
psql -X -v ON_ERROR_STOP=1 <<SQL
CREATE ROLE runner LOGIN PASSWORD '$DB_PASSWORD';
ALTER DATABASE $DB_NAME OWNER TO runner;
CREATE EXTENSION vector;
SQL
printf 'bind 127.0.0.1\nport 56473\ndir %s\nrequirepass %s\nappendonly yes\n' "$root" "$REDISCLI_AUTH" > "$root/redis.conf"
start_redis() {
    redis-server "$root/redis.conf" >> "$root/redis.log" 2>&1 &
    redis_pid=$!
    sleep 1
    kill -0 "$redis_pid"
    redis-cli -p 56473 ping | grep PONG
}
start_redis
python -m alembic upgrade 7e2ef86938b1
python -m alembic upgrade head
python -m alembic check
python -m celery -A evalarena.jobs.celery_app:celery_app worker --pool=prefork --loglevel=WARNING >"$root/worker.log" 2>&1 &
worker=$!
for attempt in {1..12}; do
    kill -0 "$worker"
    if python -m celery -A evalarena.jobs.celery_app:celery_app inspect ping --timeout=3 >"$root/ping.log" 2>&1; then break; fi
    sleep 2
done
grep -q pong "$root/ping.log"
status=0
targets=(tests/database tests/test_pgvector_retriever.py tests/test_agent_{memory,demos,team,benchmark}.py)
if [[ $# -gt 0 ]]; then targets=("$@"); fi
python -m pytest -q "${targets[@]}" --tb=short -rs --junitxml="$root/integration.xml" || status=$?
kill -TERM "$worker"
wait "$worker" || true
worker=""
pg_dump -Fc -f "$root/test.dump"
counts="SELECT 'experiments', count(*), md5(string_agg(row_to_json(t)::text, '' ORDER BY row_to_json(t)::text)) FROM experiments t
UNION ALL SELECT 'jobs', count(*), md5(string_agg(row_to_json(t)::text, '' ORDER BY row_to_json(t)::text)) FROM jobs t
UNION ALL SELECT 'metrics', count(*), md5(string_agg(row_to_json(t)::text, '' ORDER BY row_to_json(t)::text)) FROM evaluation_metrics t"
before=$(psql -XAt -c "$counts")
pg_ctl -D "$root/data" -m fast -l "$root/postgres.log" -w restart
test "$before" = "$(psql -XAt -c "$counts")"
createdb evalarena_restore_test
pg_restore --exit-on-error -d evalarena_restore_test "$root/test.dump"
test "$before" = "$(psql -XAt -d evalarena_restore_test -c "$counts")"
echo "Restart and restore counts $before"
redis-cli -p 56473 set rehearsal ok
kill -TERM "$redis_pid"
wait "$redis_pid"
redis_pid=""
start_redis
test "$(redis-cli -p 56473 get rehearsal)" = ok
echo "Redis append-only restart passed"
exit "$status"
