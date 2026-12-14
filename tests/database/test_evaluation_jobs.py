# Exercise the actual Celery task and fenced PostgreSQL transactions with controlled inference.
import json
from unittest.mock import Mock

import pytest

from evalarena.api.services import rag_evaluation_service as service
from evalarena.database.repositories import ExperimentRepository
from evalarena.jobs.job_service import JobService
from evalarena.jobs.tasks.training_tasks import evaluate_rag

pytestmark = pytest.mark.postgresql


@pytest.mark.parametrize("invalid", [False, True])
def test_evaluation_job_fences_results(postgres_transaction, monkeypatch, invalid):
    fact = "Cedar stores files."
    monkeypatch.setenv("RAG_JOB_PROTOCOL", "full-v2")
    nli = Mock()
    nli.verify_claim.return_value = {"status": "Supported", "confidence": 0.98}
    monkeypatch.setattr(service, "_worker_nli", lambda: nli)
    judge = Mock()
    if invalid:
        judge.return_value = "bad json"
    else:
        judge.side_effect = [
            json.dumps(dict(status="Supported", evidence=fact, reason="Exact statement.")),
            '{"score":1}',
            '{"topic":"relevant"}',
        ]
    monkeypatch.setattr(service.OllamaGenerator, "generate", judge)
    jobs = JobService()
    job = jobs.submit_job(
        "rag_evaluation",
        dict(question="What does Cedar do?", prediction=fact, reference=fact, context=fact),
        publish=False,
    )
    if invalid:
        with pytest.raises(RuntimeError, match="Background execution failed"):
            evaluate_rag.run(str(job.id))
    else:
        assert evaluate_rag.run(str(job.id))["status"] == "completed"
    current = jobs.get_job(job.id)
    assert current.status == ("failed" if invalid else "completed")
    assert current.experiment_id
    if not invalid:
        assert current.result is not None
        assert current.result["scoring_protocol"] == "full-v2"
        assert current.result["claim_statuses"] == ["Supported"]
        assert current.progress == 100 and fact not in str(current.result)
    with postgres_transaction() as session:
        exp = ExperimentRepository(session).get_details(current.experiment_id)
        assert exp is not None
        assert len(exp.metrics) == (0 if invalid else 6)
        assert fact not in str(exp.configuration)
    assert evaluate_rag.run(str(job.id))["status"] == "skipped"
