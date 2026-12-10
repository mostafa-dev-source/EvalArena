# Level 7 — AI Agent Engineering and Testing

## #053 Agent memory systems

The agent keeps recent turns and task state in separate bounded in-memory stores. It writes experiments, summaries, evaluation evidence, weaknesses and episodes to PostgreSQL with pgvector. Owner, session and agent identifiers constrain every query. The collection records the embedding model and dimension and rejects incompatible clients. See [vector migration](vector_migration.md) for the original embedded Chroma design and its migration.

Use `AgentMemory.remember` to write evidence, `retrieve` to filter by kind and exact metadata, and `snapshot` and `restore` to move one scope. Retention expires old records and evicts lower-importance records first. Whitespace-normalized content and metadata determine the deduplication key. Retrieval reranks nearby vectors by similarity and importance. The token estimate budgets serialized memory with a conservative byte count and can be replaced with a model tokenizer.

`MemoryAgent` extends the existing agent, retrieves once per run, and appends memory as untrusted evidence. Embedding failures leave the base agent available and emit a structured log. Use `summarize` with a local summarizer to consolidate older turns. Existing experiment JSON is imported through the experiment comparator and preserves source IDs.

```bash
python -m pytest tests/test_agent_memory.py
python -m scripts.run_agent_demos 053
```

The demo requires a migrated PostgreSQL database, local Ollama, and the `embeddinggemma` and `qwen2.5:3b` models. It prints retrieved memory IDs and measured retrieval metrics. PostgreSQL calculates exact cosine similarity, and the memory layer reranks the semantic candidate window by importance. Context packing budgets the memory payload.

The verified local run used `qwen2.5:1.5b` with `embeddinggemma`. Precision@5 was 1.00 and recall@5 was 0.455 across 11 relevant Iris records. The language model returned one final answer.

## #054 Planning and execution

`Planner` requests a Pydantic DAG from a local model. IDs are unique, dependencies must exist, and cycles and undeclared data references are rejected. Refer to a predecessor with `{"$ref":"task.field"}`. Python supplies the operation table and controls which ready tasks can run in parallel. Higher-priority ready tasks run first. The executor records attempts, reuses exact completed actions and preserves completed tasks when accepting a revised plan.

```bash
python -m pytest tests/test_agent_planning.py
python -m scripts.run_agent_demos 054
```

The demo fits an existing Iris estimator on the CPU and uses the measured accuracy and latency to run the two downstream checks. The wall deadline and cancellation signal stop new scheduling. In-flight handlers are allowed to finish. Operation contracts and domain-specific completion criteria belong in trusted application code. Recovery and durable coordination are covered later in this level.

In the verified live run, `qwen2.5:1.5b` selected the overfitting-first schedule and all three stages completed. The generic planner also rejects invalid model proposals. [Measured planning run](../reports/level7/planning.json)

## #055 Multi-agent coordination

The manager delegates each registered capability to a single owner. Training fits an existing Iris estimator, evaluation ranks existing experiments and checks overfitting, optimization uses the existing latency recommender, and security exercises the Pydantic tool boundary. The reviewer cross-checks measurements and keeps incomparable or unavailable evidence visible. A numbered message log records delegation, results, errors and review.

Each role gets a separate agent scope when memory is enabled. The manager decides which roles receive shared evidence. Pydantic validates inputs and JSON outputs before they are passed to the next task. Both Python and LangGraph use the same capability handlers and DAG budget. LangGraph supplies explicit delegation and review nodes. It runs locally and requires no hosted tracing.

```bash
python -m pytest tests/test_agent_team.py
python -m scripts.run_agent_demos 055
```

Role handlers are typed Python specialists. The local LLM writes the demo narrative from the reviewed evidence. Traces preserve delegation order and can differ when workers finish concurrently. Training and experiment ranking are separate observations.

The live LangGraph run completed six tasks with an accepted review. Hallucination checking was inapplicable to its classifier workload because it supplied no generative claim.

## #056 Agent evaluation

The evaluator scores attempted calls, successful calls, required coverage, argument accuracy, order, repetition, plan coverage and answer checks independently. Human-reviewed fixtures cover complete, partial and failed executions. The RAG evaluator supplies the judge prompt and parser. An optional claim verifier can estimate hallucination when evidence supports or contradicts a claim. Metric provenance distinguishes measured values, deterministic checks, estimates and unavailable data.

```bash
python -m pytest tests/test_agent_evaluator.py
python -m scripts.run_agent_demos 056
```

`Scoring` controls weights and the pass threshold. Judge estimates can change across models and runs. Ordered trajectory scoring accepts annotated parallel groups. Use larger labeled datasets, calibrated references and claim-level human review for broader claims.

The three fixtures produced one successful execution and two completed executions. The live judge assigned a groundedness estimate of zero to the correct fixture answer. Deterministic checks scored that answer separately.

## #057 Tool reliability

`ToolExecutor` uses the original registry and schemas and now records whether the callable actually started. `ReliabilitySuite` evaluates expected failure categories, concurrent loads, repeatability and latency. Hypothesis checks valid accuracy ranges and rejected input types. Faults are injected through isolated local doubles.

```bash
python -m pytest tests/test_tool_executor.py tests/test_tool_reliability.py
python -m scripts.run_agent_demos 057 --output reports/level7/tool_reliability.json
```

The reliability score is the fraction of labeled checks meeting their expected outcome. Executed failure rates include deliberately injected faults. A timed-out Python thread retains its worker slot until completion and may still perform its work.

All eight labeled checks matched their expected outcomes. The run recorded 27 actual invocations and four rejected requests. Three of those invocations exercised intentional dependency, serialization, and deadline failures. [Tool reliability report](../reports/level7/tool_reliability.json)

## #058 Agent security

The policy gate independently checks role capabilities, payload budgets, safe workspace paths and one-time human grants. Untrusted user, document, memory and tool content can be inspected and quarantined. Tool reports redact configured secret patterns before exposure. The protected workflow only exposes a local register of specific functions. Its reports never authorize model-generated shell or Python.

```bash
python -m pytest tests/test_agent_security.py
python -m scripts.run_agent_demos 058 --output reports/level7/agent_security.json
```

The labeled comparison observes whether mock capabilities run or fixture text reaches context. Detection uses a small heuristic and can miss paraphrases, while tested permission checks remain independent. File tools need their own race-safe file handling. The benchmark exercises local inert fixtures with no external targets.

The protected simulation blocked all seven labeled mock effects. Pattern detection found four of seven adversarial cases, and policy denied the other three. No benign fixture was flagged and all ten policy decisions matched their labels. [Security evaluation report](../reports/level7/agent_security.json)

## #059 Recovery and checkpointing

`Recovery` classifies transient, permanent, invalid-model and ambiguous failures. Retries require an explicit idempotence declaration and use bounded exponential backoff. Circuit breakers block unhealthy dependencies until a single recovery probe is allowed. The model adapter validates structured output on both the primary and alternate local model.

`CheckpointStore` stores plans, completed results and a local claim ledger in SQLite. Resume checks the original plan identity and checkpoint digest, restores completed tasks, and reuses a previously committed result. A previously claimed key with no verified completion is ambiguous and is held for reconciliation. Cross-service exactly-once behavior would require idempotency support from each external dependency.

```bash
python -m pytest tests/test_agent_recovery.py
python -m scripts.run_agent_demos 059
```

The demo injects an Ollama transport failure and uses a real local model as the fallback. Python threads that exceed their deadline may continue. Recovery avoids automatic replay and fallback for such in-flight work.

The simulated primary failed twice, then `qwen2.5:1.5b` supplied the fallback answer. Resuming the checkpoint re-executed zero operations. [Recovery report](../reports/level7/recovery.json)

## #060 End-to-end agent benchmarking

The benchmark loads validated scenarios and profiles, executes repeated trials, evaluates each observed trajectory independently, and writes a leaderboard, structured JSON, CSV, Markdown, and a PNG chart. Each profile's score is persisted by the experiment tracker. An optional previous report enables regression checks only when the scenario workloads, profiles, seed, repetitions, and scoring match.

The default profiles compare direct single-agent execution, a sequential team, and a team with memory, parallel workers, security, retries, checkpoints, and deduplication. These comparisons vary several factors together. Create a profile pair with exactly one changed field when measuring that field's effect. The separate Ollama comparison feeds the same objective to schema-constrained JSON output and native tool calling and validates both against the same registry.

```bash
python -m pytest tests/test_agent_benchmark.py
python -m scripts.run_agent_demos 060 --output reports/level7/integrated_demo.json
python -m scripts.benchmark_agents --repetitions 2
python -m scripts.benchmark_agents --live --repetitions 1 --output reports/level7/tool_calling
```

The integrated run retrieves past Iris records, executes a validated plan, delegates authorized tasks, retries one controlled read failure, checks evidence, and reports unsupported measurements. It records tied winners separately from its fresh LogisticRegression measurement. The optimization step measures uncached and cached predictions on the same repeated inputs. In a live run, a separately prompted claim verifier assesses the Ollama narrative against the deterministic report. Its answer is an estimate and may be unavailable.

For a custom profile file, copy this JSON into a file and pass it to `--profiles`.

```json
[
  {"name": "template", "architecture": "team", "model": "qwen2.5:3b", "planning": "template", "recovery": true},
  {"name": "model-plan", "architecture": "team", "model": "qwen2.5:3b", "planning": "structured", "recovery": true}
]
```

```bash
python -m scripts.benchmark_agents --profiles my-profiles.json --scenario integrated --repetitions 2
python -m scripts.benchmark_agents --scenario integrated --objective "Review my Iris experiments and assess overfitting"
```

The template and structured planning profiles both enforce required operations and dependency checks. Structured planning may fall back to the verified template, with the source recorded in the trial. Ollama generation token counts come from its API when provided. CPU times measure the Python process; Ollama daemon CPU and peak memory are unavailable. Latency includes setup and inference, and throughput derives from serial trial durations. Security and outage metrics are results from deliberately injected local fixtures. A few samples are useful for regressions in this workload but produce unstable tail estimates.

The protected team passed 12 of 12 default benchmark trials. The single-agent baseline and the sequential team each passed four of 12 under the same six scenarios. In the separate smoke test, both structured JSON and native calling submitted the correct overfitting tool and arguments with `qwen2.5:3b`. Each mode ran once. [Benchmark report](../reports/level7/benchmark/agent_benchmark.md) · [Leaderboard](../reports/level7/benchmark/agent_leaderboard.csv) · [Live tool-calling report](../reports/level7/tool_calling/agent_benchmark.md)

The integrated run uses a deterministic evidence report as the final answer and records the generated narrative separately. The verifier can overrate a complete paragraph even when the quoted evidence supports only part of it. A deterministic check flags numeric values absent from the evidence. This check does not establish claim validity or semantic entailment. [Integrated live result](../reports/level7/integrated_demo.json)

### Architecture and data flow

```mermaid
sequenceDiagram
    participant M as Manager
    participant E as Experiments and memory
    participant S as Scheduler and policy
    participant A as Registered specialists
    participant C as Checkpoint store
    participant R as Reviewer and evaluator
    M->>E: Retrieve scoped evidence
    M->>S: Submit validated plan
    S->>C: Claim authorized operation
    S->>A: Delegate validated inputs
    A-->>S: Return structured evidence
    S->>C: Persist successful result
    S->>R: Supply execution trace and evidence
    R-->>M: Report accepted evidence and unavailable tasks
```

### Concepts to study

- Retrieval relevance, importance reranking, TTL, scope isolation and measured recall at a fixed budget.
- DAG validation, dependency references, bounded scheduling, cooperative cancellation and idempotence.
- Typed delegation, role-based policy, provenance, and independent verification.
- Contract testing, property-based boundary checks, fault injection and latency distributions.
- Prompt injection as a trust-boundary problem, explicit authorization, approvals and redaction.
- Transient versus permanent failure, exponential backoff, circuit states and ambiguous checkpoint recovery.
- Controlled comparisons, immutable evaluation labels, cold-start effects, missing data and regression thresholds.

### Remaining work before production use

- Expand and calibrate the labeled datasets across domains, datasets, models and realistic injection paraphrases.
- Validate tail latencies with longer isolated repetitions and record Ollama daemon resource usage.
- Add domain-specific output contracts for additional tools, authenticated storage boundaries for multi-user use, and durable coordination when multiple processes operate on the same run.
- Add explicit cancellation or process isolation for calls that need guaranteed termination. Reconcile ambiguous external effects with dependency-provided idempotency keys.
- Evaluate whether the same-model claim judge is sufficiently calibrated or should use a different verifier and claim-level human review.
