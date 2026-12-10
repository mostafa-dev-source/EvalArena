# Challenge #069 study guide

The benchmarks use the prepared `evalarena_load_test` database on PostgreSQL port 5434, Redis on port 6380, and the API at `http://127.0.0.1:8001`. The fixture data and synthetic engineer accounts belong to this environment. Run commands from the repository root in the existing WSL environment.

```bash
source ~/.venvs/evalarena/bin/activate
source ~/.config/evalarena/load-test.env
export DB_HOST=127.0.0.1 DB_PORT=5434 DB_NAME=evalarena_load_test DB_USER=evalarena_load_user
export REDIS_BROKER_URL=redis://127.0.0.1:6380/0 REDIS_RESULT_BACKEND=redis://127.0.0.1:6380/1
export AUTH_REDIS_URL=redis://127.0.0.1:6380/2
python -m scripts.load_testing.verify_data
```

If distribution is missing, run `python -m scripts.load_testing.distribute_data` and verify again. This uses deterministic IDs and retains existing synthetic rows, including the baseline account's records. Verify the initial counts before running real training workloads, which add new jobs and experiments.

## Authenticated load

```bash
python -m scripts.load_testing.multi_user_load --users 10 25 50 100 --spawn-rate 2 --duration 60
python -m evalarena.scalability.scalability_report reports/scalability/authenticated-<run>
```

The first command prepares all required sessions by real login before it starts the Locust runner. It paces login batches against the existing 12-per-minute limit, verifies the initial minimum access-token lifetime, and checks the API identity, dataset versions, leaderboard, and cross-account isolation before admitting an account. Each virtual user claims a single account. Report files distinguish ramp time, the steady phase, active users, and accounts that actually issued requests. HTTP 429 responses remain visible in the failure counts and in a separate response code count. P95 means 95% of observed requests completed at or below that response time. Inspect both throughput and latency as concurrency changes. [Locust API](https://docs.locust.io/en/stable/api.html)

Add `--pid PID` with the local API or database process PID to collect CPU usage, resident memory, and thread counts for that process. Process CPU may exceed 100% when it uses more than one core. A high CPU sample or a rise in P95 identifies a point for further investigation. Controlled comparisons and server-side evidence establish the cause.

### Paired before-and-after run

The replica profile in [target.py](../scripts/load_testing/target.py) uses its own PostgreSQL database and Redis listener. Start a baseline API from commit `ecd4f51` on port 18000 and the optimized API on port 18001, both against the same verified synthetic fixture. Give the two APIs the same replica signing key and Redis rate-limit store. Keep the default 12 logins per minute, 180 authenticated requests per account per minute, and 900-second token lifetime. Supply the synthetic account password through the local environment or an interactive terminal prompt.

```bash
export EVALARENA_LOAD_PROFILE=replica
python -m scripts.load_testing.compare_api --baseline-pid "$BASELINE_PID" --optimized-pid "$OPTIMIZED_PID"
```

The runner prepares the shared sessions once, then measures 30-second steady stages at 10, 25, 50, and 100 users for both variants. It alternates variant order and writes separate JSON/CSV evidence for each variant. Compare endpoint latency and whole-workload throughput independently. This paired run uses shorter steady stages than the historical 60-second runs.

## PostgreSQL, vectors, and background jobs

```bash
python -m evalarena.scalability.benchmark --vectors 10000 --threads 12
python -m scripts.load_testing.job_load --concurrency 1 2 4 --jobs 8
```

The database benchmark records scoped plans and compares connection acquisition with no pooling and fixed pools of five and ten connections. Its query loader comparison counts SQL statements and checks equivalent experiment responses. Its vector comparison uses one transaction-local synthetic corpus and exact cosine top-10 as the reference. HNSW recall@10 measures the fraction of exact neighbors found with each search setting. Compare the actual query plan, latency, recall, index size, and build time before deciding to add an index. [pgvector exact and approximate search](https://github.com/pgvector/pgvector/tree/v0.8.1#querying)

The worker benchmark creates a dedicated queue and a prefork worker for each measured concurrency, queues one warm-up job per worker slot, then times real two-epoch training jobs. It reports queue delay, execution time, throughput, peak concurrent jobs, terminal status, and attempt count. It leaves the existing API, worker and dispatcher running. Training results produced here are real measurements of the synthetic test workload. Keep them separate from the seeded historical metrics.

If the isolated RAG knowledge base has an administrator-managed index and its configured local generator is available, `python -m scripts.load_testing.rag_load --users 2 --duration 60` measures the full HTTP query path. The PostgreSQL benchmark measures nearest-neighbor search independently of model inference.

## Reading the evidence

Compare repeat runs using the same fixture size, workload mix, PostgreSQL settings and hardware. Review the original CSV evidence and each new run directory under [reports/scalability](../reports/scalability/). Run benchmarks sequentially when attributing API or worker capacity. Compare absolute improvements alongside any retry, recall, latency, or isolation tradeoff. The [scalability report](scalability_report.md) records which checks were verified on the prepared environment.
