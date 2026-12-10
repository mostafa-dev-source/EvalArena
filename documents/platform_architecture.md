# EvalArena production architecture

EvalArena is a local AI engineering laboratory. Its service layer runs the same classical estimators, PyTorch trainers, language model fine-tuner, RAG evaluator, and AI agent teams through synchronous APIs and background jobs.

```mermaid
flowchart LR
    Browser["React dashboard"] --> Proxy["Same-origin HTTP proxy"]
    Proxy --> API["FastAPI"]
    API --> Auth["Argon2id, JWT, sessions, access policy"]
    Auth --> PostgreSQL[(PostgreSQL)]
    Auth --> Redis[(Redis)]
    API --> PostgreSQL
    Dispatcher --> PostgreSQL
    Dispatcher --> Redis
    Redis --> Celery["Celery worker"]
    Celery --> AI["Existing AI services"]
    AI --> PostgreSQL
    AI --> Checkpoints["Checkpoint storage"]
    AI --> Ollama["Local Ollama"]
    API --> Vectors["pgvector document embeddings"]
    Vectors --- PostgreSQL
    Prometheus --> API
    Grafana --> Prometheus
```

## Durable jobs

[`JobService`](../evalarena/jobs/job_service.py) stores each submission before publication. The job row also serves as the durable dispatch record. Its due timestamp, publication count, and delivery identifier let [the dispatcher](../evalarena/jobs/dispatch.py) reserve work with `FOR UPDATE SKIP LOCKED` in a short transaction. It releases the database lock before publishing and reschedules delivery if confirmation fails. A delayed recheck makes a queued job recoverable when a confirmed delivery disappears.

Workers authenticate a delivery against the stored Celery task ID, claim the job under a row lock, and fence writes using the current attempt. Retries rotate the delivery ID and wait for bounded exponential backoff. A stale heartbeat can trigger a retry if the attempt has no linked persistent output. A linked experiment or agent run is finalized with the job after interruption. PostgreSQL is authoritative when Redis delivery or a Celery result is ambiguous.

[`JobExperimentPersistence`](../evalarena/jobs/execution.py) registers the experiment and links it to the job before running the model. It opens a new transaction for progress and completion. Completion and cancellation contend for the same job lock. Training progress uses completed epochs and reserves 100% for a committed success. Classical, RAG, and agent work report lifecycle and heartbeats for their whole operation. The GPT-2 checkpoint uses its assigned experiment ID, though the filesystem and PostgreSQL can still disagree if a process stops between publication and commit.

## Identity and data

PostgreSQL owns users, audit events, refresh token families, API key hashes, jobs, experiments, and agent runs. Ownership is applied in addition to role checks. Model names and server-managed dataset metadata form a shared catalog. Access to private model versions follows their linked experiments. Administrators can review legacy ownerless experiments and jobs. Trusted maintenance commands can operate on existing records through direct database services.

The dashboard uses the same API origin for credentials and data. Access tokens stay in memory. Refresh secrets live in an HttpOnly, SameSite cookie. The browser polls job detail and updates charts from stored measurements. Containers share only the state required by their responsibilities.

## Observability and boundaries

An HTTP request produces a server correlation ID and span. The job stores both the request ID and trace context. Workers attach that context during execution. Prometheus reads API process counters and operational aggregates backed by PostgreSQL and Redis. A worker response count, Redis queue depth, and a job heartbeat measure different properties and can legitimately differ.

The current architecture uses CPU model execution, one API process per local container, bounded worker concurrency, and short database transactions. Capacity measurement and public deployment are the remaining owner-led exercises in [the handover](handover_069_070.md).
