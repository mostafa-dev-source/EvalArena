# Challenge #062 — Production Database Engineering

Level 8 — Production AI Systems Engineering

## Scope and initial audit

The starting revision was `d9e94a2`. PostgreSQL 18.7 on loopback port 5433 was reachable with the configured application role. Alembic revision `178d861e6c80` had created ten core tables, including 12 historical experiments whose hashes matched the JSON source files. The role had no database-creation privilege, so integration and restore work used a separate PostgreSQL 18 cluster on loopback port 55438.

The baseline was **1,053 passed, zero failed, one optional Ollama test skipped**. The audit covered the ORM and migration chain, database and FastAPI entry points, the classification and neural trainers, fine-tuning and RAG evaluation, agent execution and recovery, benchmark instrumentation, and all runtime JSON readers and writers.

Pending cancellation fabricated a start time. The original leaderboard could mix evaluation protocols. Historical verification compared checksums without validating persisted metrics. Training and agent API paths either wrote JSON or lacked execution persistence. Existing retry statistics mixed requests rejected before execution with attempts that ran.

## Architecture

```mermaid
flowchart LR
    API[FastAPI routes] --> Services[Application services]
    Services --> AI[Local AI computation]
    Services --> Transactions[Short unit-of-work sessions]
    Transactions --> Repositories[SQLAlchemy repositories]
    Repositories --> PG[(PostgreSQL 18)]
    AI --> Chroma[(ChromaDB vectors)]
    AI --> Artifacts[Filesystem checkpoints]
    Legacy[Legacy JSON] --> Migrator[Validation and checksum verification]
    Migrator --> PG
```

```mermaid
erDiagram
    MODELS ||--o{ MODEL_VERSIONS : registers
    DATASETS ||--o{ DATASET_VERSIONS : registers
    MODEL_VERSIONS ||--o{ EXPERIMENTS : evaluates
    DATASET_VERSIONS o|--o{ EXPERIMENTS : supplies
    EXPERIMENTS ||--o{ TRAINING_RUNS : records
    EXPERIMENTS ||--o{ EVALUATION_METRICS : measures
    EXPERIMENTS ||--o{ BENCHMARKS : measures
    EXPERIMENTS o|--o{ AGENT_RUNS : relates
    AGENT_RUNS ||--o{ TOOL_EXECUTIONS : observes
```

Configuration reads credentials through Pydantic Settings. The shared engine uses pre-ping and bounded pool and connection timeouts. Every transaction and request gets its own session. The transaction scope commits or rolls back and closes the session. Client timestamps and connection sessions use UTC. No training, text generation, or agent execution runs inside the persistence transaction.

The application first commits a running experiment, computes the measurements, then atomically writes its results and terminal status. SQL failures roll back that final unit of work. The agent service captures attempts at execution time, uses the same logical call ID for retries, and records the attempt sequence, observed outcome, measured duration, and approved metadata. Completion writes the attempts and the review together.

## Schema and indexing

Revision `f71e2106a902` adds `experiments.evaluation_protocol` and `tool_executions.sequence_number`. The new constraints allow a pending experiment or agent run to be cancelled with a real finish time and an absent start time. A uniqueness constraint preserves known attempt sequence numbers within a run. Prior rows keep a null sequence or protocol where the information is absent.

The initial revision was preserved. Alembic reported no schema drift after upgrades on a clean test database, a restored copy of the existing database, and the existing database. A downgrade to the old revision cannot represent newly captured pre-start cancellations, so it may reject those rows and roll back. Plan any downgrade against a restored copy first.

UUID keys, RESTRICT foreign keys, existing identity uniqueness, JSONB payloads, and finite numeric checks remain in place. The order-sensitive tool sequence index also enforces uniqueness. The existing evaluation metric index supports the benchmark query's metric and split selection. Experiment lists use batched relationship loading, and ranking, aggregation, filtering, and pagination run in PostgreSQL.

## Existing history

All 12 JSON files validated. Their bytes were left in place. Source UUIDs, checksums, names, parameters, available training duration, metrics, measurement values, and the original timestamp text matched their stored records. Verification was read-only and a concurrent import test proved a single insert for two importers of the same controlled fixture. A conflicting fingerprint is rejected.

All 12 source timestamps lack an offset. Converting them from **UTC+02:00** gave instants within one second of the original files’ Windows last-write times. The machine's standard offset and contemporaneous Git commit offsets corroborated the finding. The previous import had used **UTC+03:00**. The reconciliation previews the change, checks the file times and stored measurements, and verifies that each stored timestamp matches the expected prior conversion before updating it. It records the prior timestamp, the corrected timestamp, and the source evidence in each row's audit metadata.

The correction was applied first to a restored copy, then to all 12 matching production rows in one transaction. Strict verification checked all 12 timestamps, source checksums, and recorded measurements with zero failures. Repeating the correction found all 12 already correct and made zero updates.

Historical data splits, model and dataset versions, and measurement methodology remain unverified. The verified leaderboards exclude these results. The migration preserves the original historical inference values and leaves their units and sample counts unspecified.

```bash
python -m scripts.migrate_experiments --validate-only
python -m scripts.migrate_experiments --utc-offset 2 --verify-existing
python -m scripts.migrate_experiments --reconcile-timestamps --utc-offset 2 --previous-utc-offset 3
python -m scripts.migrate_experiments --timezone '<confirmed IANA zone>'
python -m scripts.migrate_experiments --timezone '<confirmed IANA zone>' --apply
```

The second command verifies the original records against PostgreSQL. The third previews reconciliation and expects the original files with their write times preserved. Add `--apply` only to commit a verified correction. The last two commands preview and apply an import of new historical records after validating their timestamps and input data.

## API and compatibility

| Operation | Routes |
|---|---|
| Readiness | `GET /api/v1/database/health` |
| Model registration catalog | `GET /api/v1/models/catalog`, `GET /api/v1/models/{model_id}/versions` |
| Dataset catalog | `GET /api/v1/datasets`, `GET /api/v1/datasets/{dataset_id}/versions` |
| Experiment history | `GET /api/v1/experiments`, `GET /api/v1/experiments/{experiment_id}` |
| Experiment measurements | `GET /api/v1/experiments/{experiment_id}/training-runs`, `/metrics`, `/benchmarks` |
| Model training | `POST /api/v1/train/classical`, `POST /api/v1/train/neural` |
| Language model fine-tuning | `POST /api/v1/llm/fine-tune` |
| Structured RAG evaluation | `POST /api/v1/rag/evaluate` with `persist: true` |
| Compatible rankings | `GET /api/v1/leaderboards` |
| Persistent agent lifecycle | `POST /api/v1/agent-runs`, `GET /api/v1/agent-runs`, `GET /api/v1/agent-runs/{run_id}` |
| Agent statistics and attempts | `GET /api/v1/agent-runs/statistics`, `GET /api/v1/agent-runs/{run_id}/tool-executions`, `GET /api/v1/tool-executions/statistics` |

The original `GET /api/v1/models` still lists supported estimators. Experiment listing preserves the `total` and `experiments` envelope and historical fields, with status, protocol, and version IDs added. Neural training keeps its response shape and now returns the PostgreSQL UUID as its existing experiment identifier. `POST /api/v1/agents/run` remains the compatibility demo using local JSON; `POST /api/v1/agent-runs` is the durable entry point and uses verified PostgreSQL experiment evidence. The JSON tracker and benchmark demos remain explicit offline tools. Agent memory can ingest experiment records through `ingest_experiment_records` without a JSON dependency.

Leaderboards require a verified dataset version and an explicit evaluation protocol. Filtering also covers model version, type, split and metric. `ranking=experiments` ranks completed experiments. `ranking=models` returns one best experiment per underlying model. Ties get the same rank, and UUID ordering stabilizes pages. Training scores and test scores stay separate.

The tested classical and neural pipelines compute real accuracy, loss history where available, training duration, and overfitting gap. Classical runs also keep per-batch inference measurements and throughput. The fine-tuning integration writes loss and perplexity before and after training, trainable parameter counts, runtime, history, and a filesystem checkpoint reference. RAG answer persistence stores scores, latency and judge identity. The standalone endpoint does not have labeled retrieved IDs or a separate hallucination verifier, so it writes neither retrieval-quality scores nor standalone hallucination rates. Local cache and quantization benchmarks can be persisted with `scripts.persist_optimization_benchmark`.

## Backup and recovery

The pre-upgrade, post-upgrade, and timestamp-corrected production archives were created with PostgreSQL 18.7 and restored into separate, initially empty databases on the isolated cluster. Each restored archive matched its source's Alembic revision, row counts, and SHA-256 digests of deterministic row serializations for all ten core tables. The archives and restore proofs are retained under the ignored `outputs/challenge062/` directory. The latest archive is `production-reconciled-062.dump`, with evidence in `reconciled-restore-proof.json`. See [pg_dump](https://www.postgresql.org/docs/18/app-pgdump.html) and [pg_restore](https://www.postgresql.org/docs/18/app-pgrestore.html).

```bash
PG18='/c/Program Files/PostgreSQL/18/bin'
python -m scripts.verify_database_recovery outputs/evalarena.dump --bin "$PG18"
python -m scripts.verify_database_recovery outputs/evalarena-verification.dump --bin "$PG18" \
  --restore-database evalarena_manual_restore --restore-port 55438 \
  --restore-user evalarena_test --restore-password-file outputs/challenge062/isolated-password
```

The destination must already exist, contain an empty public schema, and end in `_restore`. Use an isolated PostgreSQL 18 database and its credentials. Verification compares a source snapshot with the restored archive, so run it during a quiet period for stable row digests. The tool takes the password from settings or the designated file and does not put it in command arguments.

Fine-tuning cannot commit a filesystem checkpoint and a PostgreSQL transaction together. The run UUID names its checkpoint. If database completion fails after checkpoint publication, keep the artifact for reconciliation and inspect the experiment status and manifest. An interrupted agent can similarly leave a running row until it is reconciled, since attempts are collected in memory and finalized in one SQL transaction.

## Verification and operating limits

The final full suite with real PostgreSQL enabled recorded **1,074 passed, zero failed, and one opt-in Ollama test skipped** in **33.30 seconds**. This added 21 passing tests to the baseline. The first targeted run encountered two Windows temporary-directory permission errors, which cleared when the suite used `--basetemp` with a fresh path under the workspace's ignored `outputs/` directory.

- Run `python -m pytest -q` for the normal suite. Set `EVALARENA_POSTGRES_TESTS=1` with `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` pointing to an isolated PostgreSQL 18 database named `evalarena_*_test`, then run `python -m pytest -q` to include real PostgreSQL tests.
- A fresh isolated database can be provisioned on a separate PostgreSQL 18 cluster with `createdb` using that cluster's own administrator. Apply `python -m alembic upgrade head` with the test environment variables before running the suite. The tests do not use SQLite as a substitute for PostgreSQL behavior.
- Real PostgreSQL checks covered lifecycle races, rollback, finite metric constraints, referential integrity, retry identity, competing historical imports, and evidence-backed timestamp correction. The in-process FastAPI client ran real classical/neural training and the six-tool agent plan. A real one-epoch CPU fine-tuning run wrote five metrics and a checkpoint outside PostgreSQL. The RAG persistence test used a deterministic judge double.
- Database readout on the existing database verified health, filtered listing, and detail readback. Synthetic performance records were created solely in the isolated test database.
- Use `python -m scripts.benchmark_database_queries --seed-rows 250 --runs 25` only with dedicated test settings. With refreshed table statistics, PostgreSQL reported **1.456 ms** execution and **16.641 ms** planning for the measured leaderboard plan. The median client query took **3.96 ms** across 25 repetitions. The experiment listing used **eight SQL statements** at page sizes 5 and 50. An earlier run immediately after seeding showed a poor plan, so fixture loading now refreshes statistics before timing.
- The cache microbenchmark used 4 model calls with caching and 20 without. A two-run GPT-2 quantization check measured 312.50 MiB original and 228.26 MiB quantized, with slower measured inference and higher perplexity after quantization.
- API exceptions return a generic database failure message. Model files and raw evaluation prompts and documents are excluded from structured storage. Agent attempt persistence uses allowlisted values plus existing redaction. Redaction is limited, and this unauthenticated API should run only locally.

## File and naming changes

- Created the additive Alembic revision, shared catalog registration helper, experiment and agent persistence services, PostgreSQL backup utilities, persistence router, and classical Iris training service.
- Updated database settings, sessions, ORM models and repositories, the historical migrator, FastAPI service wiring, and Level 7 agent and memory adapters.
- Added the named commands `verify_database_connection`, `verify_database_recovery`, `benchmark_database_queries`, and `persist_optimization_benchmark`. Existing demo and migration command paths are preserved.
- Added isolated PostgreSQL and safe API error tests. Updated the README and introduced `requirements-database.txt`. Checked Python syntax and first-line comments in all affected Python files.

## Completion status

Challenge #062 is complete. The application, schema, historical records, integration tests, and backup restoration were verified locally. The changes are in the local working tree.
