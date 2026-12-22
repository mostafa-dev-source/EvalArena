# EvalArena

**Train. Evaluate. Optimize. Deploy.**

[![Engineering Checks](https://github.com/mostafa-dev-source/EvalArena/actions/workflows/platform.yml/badge.svg?branch=main)](https://github.com/mostafa-dev-source/EvalArena/actions/workflows/platform.yml)
![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PostgreSQL](https://img.shields.io/badge/PostgreSQL-4169E1?logo=postgresql&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)

EvalArena is a self-hosted, CPU-first AI engineering laboratory for training, benchmarking, evaluating and optimizing machine learning models, large language models, retrieval-augmented generation (RAG) pipelines and AI agents.

The project brings experimentation and production-oriented systems engineering into one environment: from model selection and reproducible evaluation to asynchronous execution, persistent experiment records, security, monitoring and deployment workflows.

[Architecture](documents/platform_architecture.md) · [Quick start](#quick-start) · [Evaluation and verification](#evaluation-and-verification) · [Documentation](#documentation)

## Core capabilities

| Domain | Capabilities |
| --- | --- |
| Machine learning | Classical models, PyTorch neural networks, training experiments and generalization analysis |
| Model benchmarking | Experiment tracking, model comparisons, performance measurement and optimization |
| LLM engineering | Local model execution, transformer workflows, fine-tuning and quantization |
| RAG and evaluation | PostgreSQL/pgvector retrieval, embeddings, retrieval metrics, claim and answer evaluation |
| Agent engineering | Scoped memory, validated planning, multi-agent coordination, tool contracts, recovery and independent review |
| Platform engineering | Authenticated React dashboard, FastAPI services, durable background jobs, database migrations and operational telemetry |

## System architecture

The platform separates the user interface, API, workload execution and persistent state. CPU AI services are reused by the application and background workers; the dashboard reads recorded experiment and job measurements rather than simulated results.

```mermaid
flowchart TD
    UI[React / TypeScript dashboard] --> API[FastAPI]
    API --> DB[(PostgreSQL + pgvector)]
    DB --> D[Durable job dispatcher]
    D --> Q[Redis broker]
    Q --> W[Celery workers]
    W --> S[AI services]
    S --> DB
    S --> O[Local Ollama models]
    API -. metrics .-> M[Prometheus]
    W -. metrics .-> M
    M --> G[Grafana]
    API -. tracing .-> T[OpenTelemetry]
    W -. tracing .-> T
```

- **Persistent state:** PostgreSQL stores structured experiments, model and dataset metadata, RAG embeddings, durable agent memory and job records. Model weights remain on disk.
- **Asynchronous workloads:** A PostgreSQL-backed dispatcher delivers tasks through Redis to Celery workers, with recovery and retry mechanisms.
- **Security:** Authenticated API access, role and ownership controls, scoped memory and tool policies.
- **Observability:** Application and job metrics, readiness checks, correlation IDs and distributed tracing.

Read the [system architecture](documents/platform_architecture.md) and [security design](documents/platform_security.md) for implementation details and engineering trade-offs.

### AI agent execution

Challenges **#053–060** cover memory, planning, coordination, evaluation, tool reliability, security, recovery and benchmarking. An integrated workflow compares experiments, examines a CPU estimator's training and test performance, recommends an optimization and evaluates the resulting evidence. A manager can delegate tasks to specialist agents, while an independent reviewer checks the outcome.

```mermaid
flowchart LR
    Objective --> Manager
    Experiments --> Memory["Scoped pgvector memory"]
    Memory --> Manager
    Manager --> Plan["Validated DAG"]
    Plan --> Gate["Role and tool policies"]
    Gate --> Agents["Training, evaluation, optimization, security"]
    Agents --> Recovery["Retries and SQLite checkpoints"]
    Recovery --> Review["Independent reviewer"]
    Review --> Evaluation["Trajectory and answer evaluation"]
    Evaluation --> Reports["Reports, experiment records, leaderboard"]
```

Explore the [agent engineering guide](documents/ai_agent_engineering_and_testing.md), [benchmark report](reports/level7/benchmark/agent_benchmark.md) and [agent leaderboard](reports/level7/benchmark/agent_leaderboard.csv).

## Evaluation and verification

EvalArena emphasizes measured behavior, reproducible experiments and transparent reporting of limitations.

| Evidence | Reported or observed result | Scope |
| --- | --- | --- |
| Python regression | **1,128 passed, 0 failed, 0 skipped** | Documented WSL run, Dec 10, 2026, with PostgreSQL, Redis, Celery, security and live Ollama enabled |
| Focused integration | **16 passed** | Documented vector migration, memory concurrency, prefork timeout and audit tests, Dec 10, 2026 |
| Hosted CI | **All 4 jobs passed** | GitHub Actions run #12 on `main`, commit `cb094c3`, including Python, frontend, PostgreSQL/Redis and container smoke checks |
| CI duration | **9m 37s** | Total duration of the same successful hosted run |

Sources: [engineering verification report](documents/production_engineering_report.md) · [successful CI run #12](https://github.com/mostafa-dev-source/EvalArena/actions/runs/49397772720) · [current workflow status](https://github.com/mostafa-dev-source/EvalArena/actions/workflows/platform.yml).

These measurements describe specific test environments and revisions; they are not guarantees of model performance, production capacity or complete security. Consult the reports for baselines, methodology and remaining validation work.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Machine learning | Python, scikit-learn, PyTorch, TorchAO |
| Generative AI | Ollama, Hugging Face Transformers, Sentence Transformers |
| Application | FastAPI, React, TypeScript |
| Data and execution | PostgreSQL 18, pgvector, Alembic, Redis, Celery |
| Infrastructure | Docker, Docker Compose, GitHub Actions |
| Observability | Prometheus, Grafana, OpenTelemetry |
| Verification | pytest, integration tests, browser smoke tests, dependency audits |

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/mostafa-dev-source/EvalArena.git
cd EvalArena
```

Choose the appropriate setup for your environment:

- **Local development:** follow the [developer setup guide](documents/developer_setup.md).
- **Container-based development:** follow the [Docker and Compose guide](documents/containerization.md).

These guides contain the platform prerequisites, service configuration and startup steps. For the application interface and API, see the [dashboard guide](documents/platform_user_guide.md) and [API reference](documents/platform_api.md).

### 2. Run a local agent experiment

In Git Bash on Windows, activate the existing virtual environment and install the project and agent dependencies:

```bash
source .venv/Scripts/activate
python -m pip install -r requirements.txt -r requirements-agents.txt
ollama list
```

A fresh environment also needs PyTorch, Transformers, Sentence Transformers and Requests. The quantization benchmark uses TorchAO with CPU PyTorch; the Level 7 Iris workloads use scikit-learn. For environment creation and other operating systems, follow the developer setup guide.

Live demos require a running Ollama server at `127.0.0.1:11434`. The default generation model is `qwen2.5:3b`; semantic-memory demonstrations use `embeddinggemma`.

```bash
# Run a supported challenge from 053 to 060
python -m scripts.run_agent_demos 053

# Run the integrated agent workflow and save its report
python -m scripts.run_agent_demos 060 --output reports/level7/integrated_demo.json

# Compare local CPU agent workflows
python -m scripts.benchmark_agents --repetitions 2

# Compare live Ollama tool-call modes
python -m scripts.benchmark_agents --live --repetitions 1 --output reports/level7/tool_calling
```

The integrated demo supports `--objective "Analyze my AI model experiments ..."` within its supported workflow. Benchmark scenarios can be configured with `--scenario`, `--profiles`, `--seed` and `--baseline`.

### 3. Configure the database for persisted workflows

Use PostgreSQL 18 with pgvector enabled. Supply `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER` and `DB_PASSWORD` through environment variables or the ignored `.env` file. Do not commit credentials.

On your intended local development database, after confirming the configuration:

```bash
python -m pip install -r requirements-database.txt
python -m scripts.verify_database_connection
python -m alembic upgrade head
python -m alembic check
```

For existing experiment records, use the [database engineering report](documents/challenge_062_database_engineering.md) and [vector migration guide](documents/vector_migration.md). The historical migration commands are:

```bash
python -m scripts.migrate_experiments --validate-only
python -m scripts.migrate_experiments --utc-offset 2 --verify-existing
```

The example UTC offset is specific to the historical dataset verification; confirm it matches your source records before using it. Follow the documented backup and migration procedures.

Run the local API on loopback. Supported persisted workflow endpoints include:

| Method | Endpoint | Purpose |
| --- | --- | --- |
| POST | `/api/v1/train/classical` | Classical model training |
| POST | `/api/v1/train/neural` | Neural network training |
| POST | `/api/v1/agent-runs` | AI agent execution |

See the [API reference](documents/platform_api.md) for authentication, request schemas and other endpoints.

### LLM model catalog and generation

The authenticated `GET /api/v1/llm/models` catalog lists the mounted EvalArena GPT-2 checkpoint and installed Ollama completion models, excluding embedding-only models.

`POST /api/v1/llm/ollama/generate` accepts installed model names and bounded generation settings. The existing `POST /api/v1/llm/generate` GPT-2 contract is unchanged.

Ollama admission control is process-local. It does not coordinate across API processes or Celery workers, gate training workloads, or provide a global concurrency limit.

### 4. Run tests

```bash
# Run the default test suite
python -m pytest

# Opt in to local Ollama integration tests
EVALARENA_LIVE_TESTS=1 python -m pytest -m ollama
```

The full integration suite depends on the configured local services and optional test flags. Use the [engineering report](documents/production_engineering_report.md) for exact environments and verification procedures.

## Repository structure

```text
evalarena/
  agents/          Agent memory, planning, teams, tool policies and recovery
  benchmarking/   Model and agent benchmarks, tool reliability
  evaluation/     Model, claim and agent-trajectory evaluation
  experiments/    Experiment persistence and ranking
  rag/            PostgreSQL document retrieval and retrieval metrics
  api/            FastAPI application and services
  database/       Persistence models, repositories and migrations support
  jobs/           Dispatch and background execution
alembic/           Database schema migrations
datasets/          Datasets and evaluation fixtures
deploy/            Deployment and monitoring configuration
documents/         Engineering guides, reports and challenge notes
experiments/       Experiment records
frontend/          React and TypeScript dashboard
reports/           Measured results, charts and leaderboards
scripts/           Experiment, benchmark and operational commands
tests/             Automated regression and integration tests
.github/workflows/ Continuous integration configuration
```

## Engineering roadmap

The project is organized around an eight-level, 70-challenge learning and implementation roadmap. It connects practical AI experiments with the engineering disciplines required to operate reliable systems.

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

Level 8 covers production database engineering (#062), background execution, API security, the dashboard, containers, CI/CD and monitoring (#063–068), followed by scalability and deployment exercises (#069–070). Consult the [implementation progress](documents/implementation_progress.md) and [handover](documents/handover_069_070.md) for the status of those exercises; roadmap inclusion does not imply completion.

## Documentation

| Topic | Guide |
| --- | --- |
| Getting started | [Developer setup](documents/developer_setup.md) · [Docker and Compose](documents/containerization.md) |
| Product usage | [Dashboard](documents/platform_user_guide.md) · [API reference](documents/platform_api.md) |
| System design | [Architecture](documents/platform_architecture.md) · [Security](documents/platform_security.md) · [Monitoring](documents/platform_monitoring.md) |
| AI agents | [Agent engineering and testing](documents/ai_agent_engineering_and_testing.md) · [Benchmarks](reports/level7/benchmark/agent_benchmark.md) · [Leaderboard](reports/level7/benchmark/agent_leaderboard.csv) |
| Database | [Database engineering](documents/challenge_062_database_engineering.md) · [Vector migration](documents/vector_migration.md) |
| Validation and status | [Engineering report](documents/production_engineering_report.md) · [Implementation progress](documents/implementation_progress.md) |
| Roadmap resources | [Production study guide](documents/production_study_guide.md) · [Scalability and deployment handover](documents/handover_069_070.md) |

## Project status

EvalArena is an AI engineering laboratory with a production-oriented platform and documented validation history. The latest observed hosted workflow passed; this is not, by itself, a claim of production readiness. Review the implementation progress, benchmark methodology and release-specific verification reports before deploying or using results for broader capacity claims.

---

Developed by **[Mostafa Bayram (MostafAI)](https://github.com/mostafa-dev-source)** — AI Engineer focused on applied AI, evaluation, intelligent systems and optimization.
