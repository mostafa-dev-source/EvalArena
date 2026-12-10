# Challenge #069 progress log

## December 11, 2026 checkpoint review

The saved 10, 25, 50, and 100 user baseline contains 5,193 requests, zero failures, and zero HTTP 429s. All stages held their requested concurrency for 60 seconds. At 100 users, throughput was 45.30 requests/s and p95 was 530 ms. The second saved series had 16 failures at 25 users and p95 of 3,000 ms at 100 users. Both series are preserved. The second run lacks enough service identity and resource evidence to establish the effect of the SQL change.

The earlier PostgreSQL comparison used 40 calls per variant across 10 owners. Joining scalar relationships reduced the query count from eight to four, average latency from 29.12 ms to 19.79 ms, and p95 from 48.99 ms to 29.16 ms. The current worktree contains the change. The last full regression reported 1,130 passes, five failures from missing TorchAO, and one skipped live Ollama test.

| Task | Status |
| --- | --- |
| SQL optimization implementation | Verified. Identical responses, eight SQL statements reduced to four. |
| Celery worker scalability | Harness implemented. Verified worker comparison pending. |
| Optimized API load testing | Prior repeat contained failures. Controlled paired comparison pending. |
| Dependency fixes | Verified. The pinned TorchAO fixed all five prior quantization failures. |
| Full regression testing | Verified. 1,135 passed in the full run. The separately selected live Ollama test also passed. |
| Final documentation | Report and study guide exist. Final measurements pending. |

Next action is to verify the existing SQL change and start a paired benchmark with independently controlled API versions.

## Dependency fixes

The WSL benchmark interpreter lacked the project's pinned TorchAO 0.18.0. Installed that wheel into the disposable regression environment and added a separate scalability requirements entry point that pins Locust 2.48.0. The existing WSL interpreter and its installed packages were preserved.

- `python -m pip check` reported no broken requirements.
- The focused quantization suite passed **20 tests** in 17.76 seconds, including all five previously failing cases. TorchAO emitted one Python escape-sequence warning.
- The optional live Ollama test passed in 35.69 seconds. The focused marker selection deselected two other tests. This is additional regression evidence.

The measured improvement for this task is test recovery from five quantization failures to zero. Runtime performance is measured separately. Next action is to verify query equivalence and latency on the disposable replica.

## Full regression and security tests

The full WSL run used its own PostgreSQL 18 cluster, Redis, and a one-child Celery prefork worker. Alembic applied the complete migration chain through `4ac7618b9d12`. The worker's first ping timed out while it started. The retry succeeded before the suite ran.

- Full regression returned **1,135 passed, 0 failed, 1 skipped** in **199.00 seconds**. Database, API security, real background job, and prefork integration opt-ins were enabled.
- The single skipped case was the optional live Ollama test. It passed in the separately selected run.
- The full run emitted one TorchAO escape-sequence warning. The earlier missing-package failures are resolved.

The change restored regression coverage. This run did not measure throughput. Next action is to finish the paired API measurements and dedicated Celery workload.

## SQL optimization verification

Experiment listings now join the scalar model and dataset relationships. Metrics and training runs still load in batches, so a paginated list keeps one row per experiment. Owner filtering, ordering, and response shape are preserved.

The prepared database rejected the previously supplied database credential. I built a separate loopback replica from the same deterministic fixture, preserving the existing database, API, and Redis service. The replica verifier counted **14,061 records**, including **100 active synthetic engineers** and the baseline account, with **zero fixture or ownership issues**. PostgreSQL used pgvector 0.8.1 and Alembic revision `4ac7618b9d12`.

Across 40 calls per loader on 10 owners, the response payloads were identical. SQL statements fell from **8 to 4**. Average latency fell from **44.74 to 29.01 ms** (35.2%), and p95 fell from **69.16 to 34.87 ms** (49.6%). This measures the database-backed listing call. The paired HTTP run measures the effect on the broader authenticated workload. See [replica fixture and SQL evidence](../reports/scalability/sql-replica-verification/).

Next action is to finish the paired HTTP load stages and the Celery worker comparison.

## Celery worker scalability benchmark

PostgreSQL authentication was restored.
Isolated PostgreSQL and Redis connectivity passed.

The first benchmark was manually interrupted during
the concurrency-2 stage.

The second benchmark completed successfully:

| Workers | Jobs | Completed | Time (s) | Jobs/s |
| --- | --- | --- | --- | --- |
| 1 | 8 | 8 | 2.116 | 3.78 |
| 2 | 8 | 8 | 1.207 | 6.63 |
| 4 | 8 | 8 | 0.388 | 20.64 |

All 24 measured jobs completed without retries.
Observed peak concurrency matched each configuration.

Four workers achieved an observed 5.46x speedup
and 85.3% lower average queue latency.

Evidence: reports/scalability/celery-hzvg9tg9/

Limitations:
- Small workload and short measurement duration.
- Superlinear speedup requires further verification.
- Worker CPU and RAM measurements remain unverified.

Status: Initial Celery benchmark PASSED.

Next: repeat with a larger workload, investigate API
request failures, verify frontend, and finish documentation.

## Extended Celery scalability benchmark

Status: PASSED.

| Concurrency | Completed | Time (s) | Jobs/s |
| --- | --- | --- | --- |
| 1 | 20/20 | 2.732 | 7.32 |
| 2 | 20/20 | 1.542 | 12.97 |
| 4 | 20/20 | 0.834 | 23.98 |

Results:
- 60 measured jobs completed successfully.
- Zero failures and zero retries.
- Actual peak concurrency matched all configurations.
- Four workers achieved 3.27x speedup.
- Average queue latency reduced by 68.7%.
- Four-worker scaling efficiency: 81.9%.
- Both completed benchmarks: 84/84 successful jobs.

Evidence: reports/scalability/celery-t87xi1uh/

Limitations:
- Short synthetic training workloads.
- Worker CPU and RAM consumption not verified.
- Production capacity is not established.

Next: investigate API failures, verify frontend,
and complete final documentation.

## API failure diagnostics

- Added transport exception classification.
- Added endpoint-level failure details to JSON reports.
- Preserved the existing request timeout.
- Python compilation passed.
- Scalability regression: 8 passed, 0 failed.

Status: Implementation verified.
Live failure classification and API reliability remain pending.


## Final targeted API reliability test

Status: PASSED.

- Concurrent authenticated users: 50/50.
- Sustained duration: 60.001 seconds.
- Total requests: 1474.
- Successful requests: 1474.
- Failed requests: 0.
- Success rate: 100%.
- Average latency: 30.36 ms.
- P50 latency: 26 ms.
- P95 latency: 54 ms.
- P99 latency: 130 ms.
- Throughput: 24.57 requests/second.
- Expired sessions: 0.
- Initialization failures: 0.
- HTTP 429 responses: 0.

Evidence:
reports/scalability/authenticated-ngqgp4at/

Limitations:
The previous transport failures did not recur.
Their original root cause remains unconfirmed.
Live exception classification remains unexercised.
This local benchmark does not establish production capacity.
