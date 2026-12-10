# Challenge #069 scalability report

## Scope

The load work continues from the existing pgvector migration and synthetic fixture on PostgreSQL port 5434. The API and Redis listener already responded on ports 8001 and 6380. The application's Windows database on port 5433 is outside the benchmark. PostgreSQL and Redis security settings remain in force.

## Checkpoint evidence

| Health users | Requests | Failures | Avg ms | P95 ms | P99 ms | Req/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 139 | 0 | 5 | 9 | 15 | 4.79 |
| 50 | 1,405 | 0 | 5 | 10 | 19 | 23.54 |
| 100 | 2,763 | 0 | 6 | 12 | 37 | 46.72 |

The 4,307 requests above exercised the health endpoint. Earlier authenticated single-user runs recorded 30 and 33 requests with zero failures, and P95 fell from 180 ms to 74 ms between those runs. The existing 10-user CSV recorded 239 requests with zero failures and P95 of 54 ms. Its history reached 10 users, and the earlier harness started login preparation from the test-start hook. The original CSVs remain in [reports/scalability](../reports/scalability/).

The earlier four-stage authenticated baseline handled 5,193 requests with zero failures and held 10, 25, 50, and 100 users for 60 seconds each. At 100 users it reached 45.30 requests/s and 530 ms p95. The next saved series had 16 transport failures at 25 users and 3,000 ms p95 at 100 users. Those results retain their original evidence and are separate from the controlled baseline and optimized replica comparison.

## Current workload design

The authenticated read mix exercises model catalog, experiments, datasets, jobs, leaderboards, and current identity. Each virtual user uses its own synthetic engineer session. Session preparation precedes Locust startup and verifies a nonempty leaderboard on the expected dataset version. Tests verify that a user receives 404 for another engineer's private dataset, experiment, and job. Each run records the full-concurrency window, distinct requesters, response codes, endpoint percentiles, and resource samples.

Fixture verification compares persisted counts, deterministic ownership, and synthetic metadata. The expected count before real training is 14,061 records, including 101 accounts. Metrics from synthetic experiments carry the `synthetic-load-test-v1` protocol through their parent experiment. The account seeder now records normal creation audit events for new fixtures. It preserves the existing accounts and their history.

The new verification used a separate loopback replica because the provided credential for the prepared database was rejected. The replica contained 20 models, 60 model versions, 220 datasets, 660 dataset versions, 2,000 experiments, 10,000 metrics, 1,000 historical jobs, and 101 accounts. The verifier reported zero fixture or ownership issues. The existing services and dataset were left in place. [Replica evidence](../reports/scalability/sql-replica-verification/)

## Database and worker methods

PostgreSQL plans capture actual execution and buffers on the isolated database. The pool comparison uses the same bounded read workload with no pooling, five connections, and ten connections. The vector comparison reuses the same synthetic vectors and query set for exact cosine and HNSW with two search settings. The index lives on a transaction-local table. The worker comparison measures persisted two-epoch training jobs through dedicated Celery prefork queues, recording queue delay, training time, and terminal state.

### SQL loader verification

The optimized experiment listing joins scalar model and dataset relationships and preserves separate loading for collection relationships. A paired database check on 10 owners verified identical payloads across 40 calls per loader. Queries fell from eight to four per listing. Average latency fell from 44.74 to 29.01 ms (35.2%), and p95 fell from 69.16 to 34.87 ms (49.6%). The experiment listing retains its existing ownership checks and pagination. [SQL verification evidence](../reports/scalability/sql-replica-verification/replica-sql.json)

### Pool and vector results from the prepared lab

| Connection strategy | Client threads | Operations | End-to-end p95 | Operations/s |
| --- | ---: | ---: | ---: | ---: |
| No pool | 12 | 120 | 62.07 ms | 250.65 |
| Pool of five | 12 | 120 | 225.94 ms | 500.41 |
| Pool of ten | 12 | 120 | 47.35 ms | 441.15 |

The pool of five delivered the highest throughput and the slowest tail in this short burst. The pool of ten delivered the lowest p95. These `SELECT 1` runs were not sufficient to retune the application's defaults.

| Vector search | P95 | Recall@10 |
| --- | ---: | ---: |
| Exact cosine | 9.34 ms | 100% by definition |
| HNSW, ef_search 40 | 3.44 ms | 58.5% |
| HNSW, ef_search 100 | 4.51 ms | 81.3% |

This comparison used 10,000 vectors of 128 dimensions and 60 queries per variant. Both HNSW plans used the index. Building it took 5.65 seconds and used 8,314,880 bytes. Exact retrieval remains in place because the measured approximate results lost neighbors. [Database benchmark evidence](../reports/scalability/database-mo0gva__/benchmark.json)

Reproduction commands and measurement interpretation are in the [study guide](scalability_study_guide.md).

## Authenticated API comparison

| Users | Baseline P95 | Optimized P95 | Baseline failures | Optimized failures |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 1300 ms | 590 ms | 0 | 0 |
| 25 | 660 ms | 490 ms | 0 | 0 |
| 50 | 5800 ms | 5900 ms | 0 | 5 |
| 100 | 2600 ms | 2200 ms | 0 | 0 |

At 100 users, P95 improved by 15.4% and throughput
increased from 27.43 to 29.70 requests/second.

The optimization did not improve every measurement.
Five transport failures occurred at 50 users.
Their original cause remains unconfirmed.

Evidence: reports/scalability/api-paired-aal82mpn/

## Celery worker scalability

The extended benchmark executed 20 real training jobs
at each worker concurrency setting.

| Workers | Completed | Jobs/sec | Average queue delay |
| ---: | ---: | ---: | ---: |
| 1 | 20/20 | 7.32 | 1424.01 ms |
| 2 | 20/20 | 12.97 | 814.55 ms |
| 4 | 20/20 | 23.98 | 446.26 ms |

Four worker slots achieved:

- 3.27x throughput improvement.
- 68.7% reduction in average queue delay.
- 81.9% parallel scaling efficiency.
- Zero failed jobs.
- Zero retries.

Across both completed worker benchmarks, all 84
measured training jobs completed successfully.

Evidence:
- reports/scalability/celery-hzvg9tg9/
- reports/scalability/celery-t87xi1uh/

These short CPU training workloads do not establish
capacity for large neural networks or LLM training.

## Final targeted API reliability

| Metric | Result |
| --- | ---: |
| Concurrent authenticated users | 50 |
| Duration | 60.001 seconds |
| Requests | 1474 |
| Failed requests | 0 |
| Success rate | 100% |
| Average latency | 30.36 ms |
| P50 latency | 26 ms |
| P95 latency | 54 ms |
| P99 latency | 130 ms |
| Throughput | 24.57 requests/sec |
| Expired sessions | 0 |
| HTTP 429 responses | 0 |

The earlier transport failures did not recur.
Exception classification was added to the benchmark.
Its behavior during a live failure remains unverified.

Evidence:
reports/scalability/authenticated-ngqgp4at/

## Regression and frontend verification

- Backend regression: 1135 passed, 0 failed, 1 skipped.
- Optional live Ollama test passed separately.
- Scalability tests after diagnostic changes: 8 passed.
- Python compilation passed.
- Frontend ESLint passed.
- Frontend tests: 4 passed.
- TypeScript compilation passed.
- Production frontend build passed.

The full backend regression predates the final
benchmark diagnostic changes.

## Engineering decisions

1. Retain the verified SQL loader optimization.
2. Retain the existing database pool configuration.
3. Retain exact cosine retrieval for retrieval quality.
4. Make worker concurrency configurable.
5. Preserve authentication and rate limiting.
6. Preserve endpoint-level failure diagnostics.
7. Retain original benchmark evidence.
8. Avoid claiming production capacity from local tests.

## Final assessment

The local scalability engineering exercise is complete
within its documented benchmark scope.

Production capacity, sustained large-model workloads,
live failure classification and infrastructure-specific
performance remain deployment-stage considerations.

The next challenge is #070: Final Production Deployment.

## Authenticated API comparison

| Users | Baseline P95 | Optimized P95 | Baseline failures | Optimized failures |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 1300 ms | 590 ms | 0 | 0 |
| 25 | 660 ms | 490 ms | 0 | 0 |
| 50 | 5800 ms | 5900 ms | 0 | 5 |
| 100 | 2600 ms | 2200 ms | 0 | 0 |

At 100 users, P95 improved by 15.4% and throughput
increased from 27.43 to 29.70 requests/second.

The optimization did not improve every measurement.
Five transport failures occurred at 50 users.
Their original cause remains unconfirmed.

Evidence: reports/scalability/api-paired-aal82mpn/

## Celery worker scalability

The extended benchmark executed 20 real training jobs
at each worker concurrency setting.

| Workers | Completed | Jobs/sec | Average queue delay |
| ---: | ---: | ---: | ---: |
| 1 | 20/20 | 7.32 | 1424.01 ms |
| 2 | 20/20 | 12.97 | 814.55 ms |
| 4 | 20/20 | 23.98 | 446.26 ms |

Four worker slots achieved:

- 3.27x throughput improvement.
- 68.7% reduction in average queue delay.
- 81.9% parallel scaling efficiency.
- Zero failed jobs.
- Zero retries.

Across both completed worker benchmarks, all 84
measured training jobs completed successfully.

Evidence:
- reports/scalability/celery-hzvg9tg9/
- reports/scalability/celery-t87xi1uh/

These short CPU training workloads do not establish
capacity for large neural networks or LLM training.

## Final targeted API reliability

| Metric | Result |
| --- | ---: |
| Concurrent authenticated users | 50 |
| Duration | 60.001 seconds |
| Requests | 1474 |
| Failed requests | 0 |
| Success rate | 100% |
| Average latency | 30.36 ms |
| P50 latency | 26 ms |
| P95 latency | 54 ms |
| P99 latency | 130 ms |
| Throughput | 24.57 requests/sec |
| Expired sessions | 0 |
| HTTP 429 responses | 0 |

The earlier transport failures did not recur.
Exception classification was added to the benchmark.
Its behavior during a live failure remains unverified.

Evidence:
reports/scalability/authenticated-ngqgp4at/

## Regression and frontend verification

- Backend regression: 1135 passed, 0 failed, 1 skipped.
- Optional live Ollama test passed separately.
- Scalability tests after diagnostic changes: 8 passed.
- Python compilation passed.
- Frontend ESLint passed.
- Frontend tests: 4 passed.
- TypeScript compilation passed.
- Production frontend build passed.

The full backend regression predates the final
benchmark diagnostic changes.

## Engineering decisions

1. Retain the verified SQL loader optimization.
2. Retain the existing database pool configuration.
3. Retain exact cosine retrieval for retrieval quality.
4. Make worker concurrency configurable.
5. Preserve authentication and rate limiting.
6. Preserve endpoint-level failure diagnostics.
7. Retain original benchmark evidence.
8. Avoid claiming production capacity from local tests.

## Final assessment

The local scalability engineering exercise is complete
within its documented benchmark scope.

Production capacity, sustained large-model workloads,
live failure classification and infrastructure-specific
performance remain deployment-stage considerations.

The next challenge is #070: Final Production Deployment.
