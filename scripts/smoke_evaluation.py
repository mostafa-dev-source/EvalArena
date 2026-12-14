# Exercise offline GPT-2 and local Ollama with the isolated test database.
import gc
import json
import os
from pathlib import Path
from tempfile import mkdtemp

from sqlalchemy import text

from evalarena.api.schemas.llm import FineTuningRequest, GenerationRequest
from evalarena.api.services.fine_tuning_service import FineTuningService
from evalarena.api.services.llm_service import LLMService
from evalarena.database.config import get_database_settings
from evalarena.database.connection import session_scope
from evalarena.database.repositories import ExperimentRepository
from evalarena.database.services.experiment_service import ExperimentPersistenceService
from evalarena.jobs.job_service import JobService
from evalarena.jobs.tasks.training_tasks import evaluate_rag


def main():
    cfg = get_database_settings()
    if (
        cfg.db_host != "127.0.0.1"
        or cfg.db_name != "evalarena_070_test"
        or cfg.db_port != 56470
        or os.getenv("OLLAMA_HOST") != "http://127.0.0.1:11434"
        or os.getenv("HF_HUB_OFFLINE") != "1"
    ):
        raise SystemExit("Requires the isolated PostgreSQL fixture and offline local models")
    with session_scope() as session:
        if session.scalar(text("select current_database()")) != cfg.db_name:
            raise SystemExit("Test database mismatch")
    root = Path("outputs")
    root.mkdir(exist_ok=True)
    target = Path(mkdtemp(prefix="smoke070-", dir=root))
    request = GenerationRequest(prompt="EvalArena measures", max_new_tokens=4, seed=42)
    result = LLMService().generate(request)
    print("Base generated tokens", result.generated_tokens, flush=True)
    gc.collect()
    training = FineTuningService(output_directory=target, persistence=ExperimentPersistenceService())
    report = training.fine_tune(FineTuningRequest(epochs=1, num_layers=1, max_length=32, batch_size=1))
    checkpoint = target / report["experiment_id"]
    gc.collect()
    reloaded = LLMService(model_path=checkpoint).generate(request)
    print("Reloaded generated tokens", reloaded.generated_tokens, flush=True)
    gc.collect()
    os.environ["RAG_JOB_PROTOCOL"] = "full-v2"
    service = JobService()
    case = json.loads(Path("datasets/evaluation_v1/dev.json").read_bytes())[0]
    job = service.submit_job(
        "rag_evaluation",
        dict(
            question=case["question"],
            context=case["evidence"],
            prediction=case["answer"],
            reference=case["reference"],
        ),
        publish=False,
    )
    outcome = evaluate_rag.run(str(job.id))
    current = service.get_job(job.id)
    assert outcome["status"] == "completed" and current.progress == 100
    assert current.experiment_id is not None and current.result is not None
    with session_scope() as session:
        record = ExperimentRepository(session).get_details(current.experiment_id)
        assert record is not None
        assert len(record.metrics) == 6 and case["answer"] not in str(record.configuration)
    summary = {
        k: report[k]
        for k in (
            "epochs_trained",
            "training_time",
            "training_examples",
            "validation_examples",
            "before",
            "after",
        )
    }
    summary.update(
        base_tokens=result.generated_tokens,
        reloaded_tokens=reloaded.generated_tokens,
        evaluation={k: v for k, v in current.result.items() if k != "experiment_id"},
        persisted_metrics=len(record.metrics),
        progress=current.progress,
    )
    print(json.dumps(summary, allow_nan=False), flush=True)
    (target / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
