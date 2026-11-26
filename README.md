# EvalArena

EvalArena is a local AI testing and training laboratory for model training, benchmarking, evaluation, optimization, and agent testing. The original roadmap continues from machine learning through production AI engineering. This workspace implements Level 7 challenges **#053–060**.

## Level 7

The engineering workflow ranks comparable experiments, measures a CPU estimator, checks its training and test gap, recommends and benchmarks an optimization, and validates tool contracts. A manager can delegate the work to specialists, and a reviewer checks the evidence independently. The benchmark compares these workflows with a single-agent runner.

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
python -m pip install -r requirements.txt -r requirements-level7.txt
ollama list
```

A fresh environment also needs PyTorch, Transformers, Sentence Transformers and Requests for the existing model and evaluation suite. The quantization benchmark uses TorchAO with CPU PyTorch. Level 7's Iris workloads use scikit-learn on the CPU. The live demos use an Ollama server on `127.0.0.1:11434`. They default to `qwen2.5:3b`, and the semantic-memory demos use `embeddinggemma`.

```bash
# Run individual demos with any supported challenge number from 053 to 060
python -m scripts.level7 053
python -m scripts.level7 060 --output reports/level7/integrated_demo.json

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

See the [Level 7 engineering guide](documents/level7.md), [benchmark report](reports/level7/benchmark/agent_benchmark.md), and [agent leaderboard](reports/level7/benchmark/agent_leaderboard.csv).
