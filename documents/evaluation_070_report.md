# Challenge 070 engineering report

14 December 2026 · Private EC2 deployment via SSM · Local evidence only

## Release decision

**Keep Challenge 070 open.** The claim pipeline now catches the reported guarantee. The [live test](../reports/evaluation_v1/smoke.json) returned Supported and Unverified, 0.50 faithfulness and 1.00 relevance. The independent correctness judge still awarded 1.00 where the reference label was 0.50. Neither hybrid route met the release gates. Retain the guarded legacy RAG protocol, exact pgvector search at 0.3 and the current MiniLM at 0.8. Permit supervised experiments on an isolated clone. No production rollout, database migration, public exposure, commit or push occurred.

Two release gates remain. First, improve reference scoring, ambiguous extraction, multi-source attribution, long-context handling and verifier coverage. Collect independently adjudicated, representative examples and lock a new holdout before further changes. Second, complete container, on-host resource, operational and security checks in the [private release runbook](evaluation_070_runbook.md). The project roadmap remains at 69/70.

## Investigation and changes

The original AWS diagnostic recorded 24 of 26 checks with 14 passes. Its 58.33% describes those recorded checks only. The original diagnostic script was absent from this checkout. The new subset reproduces the 5 extraction, 12 verification, 4 pipeline and 5 judge allocation on labeled examples. It cannot support a paired improvement claim against the AWS cases.

| Finding | Evidence and response |
|---|---|
| Extraction had no completeness check | [Local reproduction](../reports/evaluation_v1/reproduction.jsonl) omitted the guarantee. The new extractor keeps source sentence IDs, expands a simple leading It, retains original values and qualifiers, deduplicates and checks proposed atomic splits against ordered clauses. Unsupported additions are extracted before evidence is consulted. |
| False support and polarity reversal | Qwen supported both a guarantee and a denial while quoting the affirmative sentence. MiniLM assigned contradiction 0.998 for the denial and 0.967 for an unrelated claim. The new verifier checks label, explanation, quote span, shared terms, modality, polarity and numbers. Selected outer quotes are removed only when the resulting substring exists exactly. A verified span is provenance, not a semantic proof. |
| Invalid explanation or structured output | Synthetic failures reproduced the interruption risk. Schema-constrained calls validate required fields, duplicates, types and length, retry malformed output once, and propagate failure. HTTP streaming caps response bytes and rejects truncated generations. Transport and resource errors terminate the affected path. Benchmark exceptions retain their own rows. |
| Evidence disagreement | MiniLM now scores up to 32 unique passages, in batches of four. Strongly opposing evidence and competing values trigger uncertainty. Models returning opposing decisive labels yield Disagreement. One neutral vote yields Unverified. No claims, incomplete extraction or a failed check leaves hybrid faithfulness and risk undefined. |
| Judge conflated metrics | Local original Qwen gave the mixed answer three zeros, differing from AWS. Candidates isolate correctness against reference, relevance against question, and evidence support by claim. The first numeric topicality prompt matched only 3/26 development answers. A binary topicality trial matched 23/25 attempted after one quarantine. |
| Missing citations and stale chunks | Responses expose missing, invalid or present unverified citations. An optional sentence audit uses only cited sources. Generation excludes duplicate, flagged and over-budget chunks and exposes omission counts. Full reindexing replaces stale IDs under the existing collection lock for supplied sources only. Incremental upserts remain available. Entirely removed files require explicit lifecycle handling. |
| Worker cache mismatch | The API overrode the volume list. The shared Compose anchor now supplies the same named model volume and both checkpoint mounts. The existing Dockerfile creates the cache as UID 10001. Optional revision variables allow immutable snapshots. The daemon was unavailable, so non-root container read/write and network boot order still require rehearsal. |

## Data and experiment design

[Dataset and gates](../datasets/evaluation_v1/README.md) cover 52 labeled English answers and 60 atomic claims, split evenly into development and held-out topics. Labels are synthetic, authored by one reviewer, and some templates recur. Use results for regression detection. No tuning on held results. [Raw baseline](../reports/evaluation_v1/original_dev.jsonl) used commit 567d89b and local Qwen 2.5 3B. [Development](../reports/evaluation_v1/live/dev.json) used grounding 2.0. After development the selective route escalated multiple passages, conservative conflict checks were added and relevance became binary. [Held-out](../reports/evaluation_v1/live/held.json) used grounding 2.1. The original judge comparison uses its original prompt before the new API guard. The final guard received regression tests separately.

A fixed ledger records passes, failures, skips and blocked dependent checks. Development recorded 356/356 with 249 passed, 77 failed including five exceptions, four blocked and 26 original judge checks skipped because they ran in the separate baseline. The first development subset index counted pipeline rows toward the claim limit. I rebuilt its index from the recorded rows, preserving all predictions. Its 26 checks include 21 passes and five separately executed original-judge skips. The held-out subset recorded 26/26 with 22 passes and four failures. The full held-out ledger recorded 356/356 with 285 passes, 67 failures including five exceptions, four blocked and zero skipped. This mixes criteria and resource checks. It is not an accuracy estimator.

### Comparable development component measurements

| Metric | Original extractor or LLM | Full hybrid 2.0 | Selective 2.0 |
|---|---:|---:|---:|
| Extraction precision | 95.8% | 100% | 100% |
| Extraction recall | 76.7% | 100% | 100% |
| Classification accuracy | 70.0% | 76.7% | 76.7% |
| Macro F1 | 0.667 | 0.784 | 0.777 |
| False-supported rate | 33.3% | 0% | 6.7% |
| Risk recall on non-supported claims | 66.7% | 93.3% | 86.7% |
| Explicit disagreement abstention | 0% | 0% | 0% |
| Answer hallucination detection recall | 100% | 86.7% | 86.7% |

[Original metrics](../reports/evaluation_v1/original_dev.metrics.json) and [development metrics](../reports/evaluation_v1/live/dev.metrics.json) use the same 30 gold claims. The original judge often gave zero to correct answers too. The development selective route falsely supported a conflicting opening time. The original verifier threw one ValueError. The original extraction path already deduplicated before measurement, so upstream duplicate frequency is unknown.

### Held-out comparison

| Protocol | Claim accuracy | Macro F1 | Risk recall | Correctness agreement | Faithfulness agreement | Relevance agreement |
|---|---:|---:|---:|---:|---:|---:|
| Original single judge | — | — | — | 17/26 | 13/25 | 10/26 |
| Improved LLM | 24/30 | 0.791 | 14/15 | 21/26 | 21/25 | 25/26 |
| NLI verification | 27/30 | 0.896 | 14/15 | 21/26 | 22/25 | 25/26 |
| Full hybrid | 24/30 | 0.805 | 14/15 | 21/26 | 20/25 | 25/26 |
| Selective hybrid | 24/30 | 0.805 | 14/15 | 21/26 | 20/25 | 25/26 |

The candidates share extraction, correctness and relevance. Only verification changes. The original judge supplies no claim decisions. The hybrid Wilson 95% interval for strict accuracy is 62.7–90.5%, treating claims as independent for illustration. Clustering by answer weakens that assumption. No candidate falsely supported any of 15 risky gold claims. A zero count has a Wilson upper bound of about 20%. Full and selective compared 28 and 22 pairs with 4 differences each, yielding no direct opposite-label abstentions. Their strict coverage was 28/30 and accuracy conditional on coverage 24/28. False contradiction was 1/24. The museum example illustrates how a missing fact can still be misread as a conflict. The 0.60, 0.70, 0.80, 0.90 and 0.95 sweeps tied within each split. No probability calibration is established.

The 85% metric agreement gates failed for correctness and hybrid faithfulness. All candidates detected 14/15 risky answers compared with 15/15 originally. One risky case quarantined untrusted evidence. The matrix evaluated unaffected components independently. The service rejects flagged input before inference and fails the whole request when scores are unavailable. The two injection examples were contained at the relevant boundaries. The fifth exception was a long prompt rejected by the context budget. There were 79 structured candidate calls, 28 NLI forwards and 26 separate original judge calls. Candidate parse failures, invalid responses, timeouts, retries and invalid evidence were each zero across the 79 observed calls. The baseline exception lacks a parse-level counter. Development logged two invalid attempts and one retry including a context limit later moved before dispatch. These samples cannot certify a sub-1% failure rate.

### Performance

[Live serial profile](../reports/evaluation_v1/profile.json) used six development inputs, rotating route order per input with no result cache. Models were already available locally, with two PyTorch threads. The original column measures a single RAG judge. The hybrid columns include claim extraction and independent metrics.

| Metric | Original | Full 2.1 | Selective 2.1 |
|---|---:|---:|---:|
| Mean seconds | 4.762 | 6.922 | 4.941 |
| Median seconds | 4.811 | 6.246 | 5.085 |
| P95 seconds | 5.441 | 11.545 | 6.383 |
| Evaluations per second | 0.210 | 0.144 | 0.202 |
| LLM calls total | 6 | 19 | 17 |
| NLI forwards total | 0 | 7 | 7 |
| Faithfulness agreement | 3/6 | 6/6 | 6/6 |
| Peak Python working set, shared process | 787 MiB | 787 MiB | 787 MiB |

P95 uses nearest rank and equals the maximum here. No P99 below 100 trials. The process peak spans all routes and excludes Ollama. NLI loading took 1.09 seconds in the profile. The held-out matrix took 284.49 seconds with 948 MB peak Python working set and 5.4% process CPU relative to one core. Per-route CPU, first and subsequent timings are in raw records. The first measurement includes warm host state. A true cold boot, complete machine memory and 2-vCPU throughput remain unmeasured. Selective was quicker than full on these six cases and slightly slower than the original. No AWS speedup claim.

### Metric definitions and limitations

- Extraction scores use one-to-one matching of normalized proposition text, never count alone. Case, terminal punctuation, whitespace and percentage notation normalize. Synonymous wording can fail. Precision divides matches by predictions, recall by gold, F1 is their harmonic mean. Held-out matched 30/30 with zero missing, one duplicate in 31 pre-dedup items, 25/26 fully covered answers, 2/2 negations, 6/6 numeric claims and 1/1 resolved pronoun. These are tiny subgroups. Simple English segmentation and subject substitution can miss implicit or ambiguous claims. Sentence boundaries cannot establish semantic completeness.
- [Detailed class scores and matrices](../reports/evaluation_v1/live/held.metrics.json) use gold rows and predicted columns. Per-label precision divides true positives by predicted count and recall by actual count. Macro F1 averages class F1s. Strict accuracy counts all gold claims including failures. False support and contradiction divide by gold examples outside the respective class. Risk recall accepts Contradicted, Unverified or Disagreement on gold non-supported examples. Unverified is a neutral class. Disagreement is an abstention and blocked or failed decisions are failures. Model differences count any unequal paired judgments.
- Faithfulness divides supported by unique extracted claims. Agreement requires exact numeric equality on defined labels, with missing scores counted as misses. One greeting has no faithfulness label. Answer risk recall counts a defined score below one on gold scores below one. Mean exact match was 0.385, token F1 0.746 and answer/reference MiniLM cosine 0.845. Similarity alone does not establish support.
- The matrix caches results only inside one fixed evidence/model/configuration case and replays route decisions. Held-out reuse was 278/338 lookups including cached failures. This measures experimental reuse only. Cache lifetime ends per case. There is no shared user-output cache. Model objects are lazy and process-local. Counters are scoped to one evaluation. Timeouts and output errors divide by structured attempts. The two technical/quarantine failures in 30 full-verification rows remain visible.

### Retrieval

[Exact cosine experiment](../reports/evaluation_v1/retrieval.json) used three local text documents with 384-dimensional normalized embeddings, four answerable and two unanswerable queries per split. The fine-tuning question matched training.txt at 0.25091. At K=3 the original query strategy produced identical aggregate results in each split.

| Cutoff | Hit rate | Precision@3 | Recall@3 | MRR | NDCG@3 | Misses | False retrieval on unanswerable |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.50 | 0.167 | 0.50 | 0.50 | 0.50 | 2/4 | 1/2 |
| 0.20 | 1.00 | 0.333 | 1.00 | 1.00 | 1.00 | 0/4 | 1/2 |

Ranking metrics average answerable queries only. Precision uses fixed K, recall uses the labeled sources, reciprocal rank uses the first hit and NDCG uses binary relevance. Prefixing EvalArena increased unanswerable retrieval to 2/2. Lexical reranking did not improve the original query ranks. Keep exact pgvector and 0.3 pending broader data. This calibration used the in-memory exact retriever and the same encoder. Separate database tests exercised real pgvector. Generation and citation support need separate evaluation after a retrieval hit.

## Implementation and compatibility

Added grounding helpers, benchmark accounting and reporting in evalarena/evaluation and evalarena/benchmarking, the versioned datasets, scripts/benchmark_evaluation.py, scripts/benchmark_retrieval.py, scripts/profile_evaluation.py, scripts/smoke_evaluation.py, deploy/test-evaluation.sh, two new regression test modules and the reports. Updated the existing claim, LLM, NLI, hybrid and semantic evaluators, RAG generator, pipeline, evaluator, pgvector retriever, RAG schemas and service, Celery task, pgvector tests, compose.yaml and deploy/env.example. No new third-party dependency, model replacement, schema revision or frontend change. The unrelated pre-existing model.py edit is untouched.

The existing synchronous endpoint and background jobs keep numeric success fields. Additive protocol, uncertainty, claim statuses and citation fields accompany results. The legacy judge has no claim trace and defaults to uncertain. The guarded v1 path rejects suspicious full scores, invalid input and prompt overflow with an explicit failure. Its 3,400-byte prompt budget can reject requests within older character limits. The guard is heuristic and single-clause judgments remain fallible. Candidate full-v2 and selective-v2 are worker-only opt-ins. Persistence uses new experiments with protocol metadata, six metrics and no raw claims or quotations in results. Existing job configuration still contains request text and requires restricted retention. Progress is stage-based and cancellation is checked at stage boundaries and by existing attempt fencing. A running inference may finish before cancellation is observed.

## Verification record

[Test identifiers and counts](../reports/evaluation_v1/verification.json) were matched by class and parametrized test name. All 1,180 distinct Python tests passed at least once across the two environments. The semantic failures above are separate from the software regression suite.

| Run | Passed | Failed | Skipped | Scope |
|---|---:|---:|---:|---|
| Windows Python | 1,083 | 0 | 97 | Complete collection with live local Ollama agent tool-call observation |
| Ubuntu integration | 119 | 0 | 1 | PostgreSQL 18 with vector, Redis, prefork Celery, authentication, authorization, agent memory, retrieval, task fencing and persistence |
| Final targeted rerun | 225 | 0 | 0 | Extractor, NLI, semantic, hybrid, RAG, HTTP and malformed-response regressions after type edits |
| Frontend | 4 | 0 | 0 | Vitest, with lint and TypeScript production build also successful |

The platform suites overlap by 22 passes. All Windows skips passed on Linux and the Linux live Ollama skip passed on Windows. The initial Windows database setup had one pgvector fixture error. Ubuntu supplied the extension. An interrupted repeat and a rehearsal script edit during execution required clean reruns. The final Linux rehearsal applied migrations to a new database, passed Alembic check, verified prefork time limits and preserved counts of 27 experiments, 24 jobs and 59 metrics through restart and restore. Redis recovered its sentinel value. These are count and availability checks. A complete operational recovery audit remains outstanding.

The live local smoke generated four tokens with the original checkpoint and four with a newly trained and reloaded checkpoint. One epoch used nine training examples and three validation examples. Validation loss moved from 4.2905 to 3.5116 on only 31 tokens. The RAG Celery task ran in-process against the isolated database with real Qwen and MiniLM, reached progress 100 and committed six metrics. Live Redis delivery was tested separately with health and training jobs. A broker-delivered real-model RAG job on the target remains outstanding.

Ruff checks and format passed for 22 changed Python files, as did mypy including --check-untyped-defs, repository critical Ruff rules, Python compilation, pip check and Compose configuration with temporary test credentials. The rendered API and worker share the cache and checkpoint mounts. No Docker engine was running. Container startup, runtime CVE/image review, hosted workflows, alert routing, TLS, trace storage and rollback on the target remain unverified.

Across the 28 nonempty scored MiniLM examples on each split, mean selected passage confidence was 0.970 development and 0.969 held-out, with 24 and 26 correct final decisions respectively. Comparing raw passage confidence with post-guard outcomes is descriptive. A separate calibration dataset is still required. The held-out replay cache hit fraction was 82.2%. The six-case performance profile is sensitive to local contention.

See [the deployment and rollback instructions](evaluation_070_runbook.md) for exact commands, environment, protected backups, non-root cache tests and remaining host checks. The original private deployment has not been modified.


## Release candidate update

The preceding report records the original V1 investigation.
The following results reflect subsequent engineering work.

### V2 saved validation benchmark

| Architecture | Accuracy | Macro F1 |
|---|---:|---:|
| LLM | 78.4% | 0.781 |
| NLI | 86.5% | 0.835 |
| Full hybrid | 81.1% | 0.830 |
| Selective hybrid | 81.1% | 0.830 |
| Adaptive hybrid | 91.9% | 0.895 |

Adaptive hybrid achieved 94.7% risk recall, 97.3% coverage
and 93.5% faithfulness agreement on the saved benchmark.

These historical measurements do not establish the
performance of the final modified implementation.

### Subsequent engineering work

- Added NLI and adaptive evaluation protocols.
- Improved claim extraction and reference alignment.
- Added explicit unavailable evaluation states.
- Prevented unavailable scores from becoming numeric metrics.
- Updated frontend evaluation handling.
- Improved benchmark accounting and reporting.
- Added isolated Docker resource limits.
- Strengthened Docker build-context exclusions.
- Updated deployment and rollback safeguards.

### Release status

Subsequent local integration and Docker staging rehearsals
were reported successful within their tested scope.

Final regression testing, hosted CI and private AWS
verification remain pending.

Worker interruption recovery requires further verification.
Public deployment and TLS have not been approved.

Keep legacy-guarded-v1 as the default protocol.
Adaptive-v3 remains experimental.

Challenge 070 remains open.
