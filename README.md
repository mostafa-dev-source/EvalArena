# EvalArena

EvalArena is a local AI testing and training laboratory for model training, benchmarking, evaluation, optimization, and agent testing.

## Learning roadmap

| Level | Focus |
| --- | --- |
| 1 | Classical Machine Learning |
| 2 | Neural Networks with PyTorch |
| 3 | Model Benchmarking and Experiment Tracking |
| 4 | Training Optimization and Generalization |
| 5 | Transformer and LLM Engineering |
| 6 | LLM and RAG Evaluation |
| 7 | AI Agent Engineering and Testing |
| 8 | Production AI Systems Engineering |

## Level 7 — AI Agent Engineering and Testing

Challenges **#053–060** cover memory, planning, multi-agent coordination, evaluation, tool reliability, security, recovery, and benchmarking. The integrated workflow ranks comparable experiments, measures a CPU estimator, checks its training and test gap, recommends and benchmarks an optimization, and validates tool contracts. A manager can delegate the work to specialists, and a reviewer checks the evidence independently. The benchmark compares these workflows with a single-agent runner.

```mermaid
flowchart LR
    Objective --> Manager
    Experiments --> Memory["Scoped Chroma memory"]
    Memory --> Manager
    Manager --> Plan["Validated DAG"]
    Plan --> Gate["Role and tool policies"]
    Gate --> Agents["Training, evaluation, optimization, security"]
    Agents --> Recovery["Retries and SQLite checkpoints"]
    Recovery --> Review["Independent reviewer"]
    Review --> Evaluation["Trajectory and answer evaluation"]
    Evaluation --> Reports["Reports, experiment records, leaderboard"]
```

### Run locally

In Git Bash on Windows, activate the existing virtual environment and install the Level 7 dependencies.

```bash
source .venv/Scripts/activate
python -m pip install -r requirements.txt -r requirements-agents.txt
ollama list
```

A fresh environment also needs PyTorch, Transformers, Sentence Transformers and Requests for the existing model and evaluation suite. The quantization benchmark uses TorchAO with CPU PyTorch. Level 7's Iris workloads use scikit-learn on the CPU. The live demos use an Ollama server on `127.0.0.1:11434`. They default to `qwen2.5:3b`, and the semantic-memory demos use `embeddinggemma`.

```bash
# Run individual demos with any supported challenge number from 053 to 060
python -m scripts.run_agent_demos 053
python -m scripts.run_agent_demos 060 --output reports/level7/integrated_demo.json

# Compare local CPU workflows and then compare actual Ollama tool-call modes
python -m scripts.benchmark_agents --repetitions 2
python -m scripts.benchmark_agents --live --repetitions 1 --output reports/level7/tool_calling

# Run the unit suite and opt into the separate local Ollama test
python -m pytest
EVALARENA_LIVE_TESTS=1 python -m pytest -m ollama
```

The integrated demo accepts `--objective "Analyze my AI model experiments ..."` within the supported engineering workflow. For other scenario mixes, use the benchmark CLI's `--scenario`, `--profiles`, `--seed`, and `--baseline` options.

### Project layout

```text
evalarena/
  agents/          Local Ollama, memory, planning, teams, tool policy, recovery
  benchmarking/   Model and agent benchmarks, tool reliability
  evaluation/     Model, claim, and agent-trajectory evaluation
  experiments/    Experiment persistence and ranking
  rag/            Document retrieval, Chroma and retrieval metrics
datasets/         Agent, security, and benchmark fixtures
documents/        Challenge notes and architecture
scripts/          Level 7 demos and benchmark CLI
tests/            Deterministic, integration, and optional Ollama tests
reports/level7/   Measured reports, charts, and leaderboards
```

See the [AI agent engineering and testing guide](documents/ai_agent_engineering_and_testing.md), [benchmark report](reports/level7/benchmark/agent_benchmark.md), and [agent leaderboard](reports/level7/benchmark/agent_leaderboard.csv).

## Level 8 — Production AI Systems Engineering

### Challenge #062 — Production Database Engineering

PostgreSQL stores structured results for the production training and agent endpoints. ChromaDB continues to handle vector retrieval, and model weights stay on disk. Use a local PostgreSQL 18 instance and supply `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` through the environment or the ignored `.env` file.

```bash
python -m pip install -r requirements-database.txt
python -m scripts.verify_database_connection
python -m alembic upgrade head
python -m alembic check
python -m scripts.migrate_experiments --validate-only
python -m scripts.migrate_experiments --utc-offset 2 --verify-existing
```

Use `POST /api/v1/train/classical`, `POST /api/v1/train/neural`, and `POST /api/v1/agent-runs` for persisted workflows. Run the API on loopback. The [database engineering report](documents/challenge_062_database_engineering.md) covers setup, the remaining API endpoints, isolated integration tests, verified backup restoration, and historical time zone verification.
