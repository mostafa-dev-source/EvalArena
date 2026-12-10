import json

import pytest

from evalarena.agents.local_llm import Generation
from evalarena.benchmarking.agent_benchmark import local_embeddings, unsupported_numbers
from scripts.run_agent_demos import DEMOS


class DemoModel:
    model = "test-double"

    def __init__(self):
        self.usage = []

    def embed(self, texts):
        return local_embeddings(texts)

    def structured(self, prompt, schema, *, system=""):
        if schema.__name__ == "IrisSchedule":
            return schema(first_task="measure", analysis_order="parallel")
        return schema(answer="Local fallback is available.")

    def complete(self, prompt, *, system="", schema=None):
        title = (schema or {}).get("title")
        if title == "MemoryAnswer":
            value = {"action": "finish", "answer": "Iris experiments were retrieved."}
        elif title == "JudgeOutput":
            value = {"correctness": 1, "faithfulness": 1, "relevance": 1}
        elif title == "ClaimVerdict":
            value = {"status": "Unverified", "evidence": "", "reason": "Mock narrative."}
        else:
            value = None
        result = Generation(json.dumps(value) if value is not None else "A mock narrative.", 10, 5, 1)
        self.usage.append(result)
        return result


@pytest.mark.parametrize(("challenge", "key"), [
    ("053", "retrieval"), ("054", "plan_source"), ("055", "review"), ("056", "reports"),
    ("057", "executed_latency_ms"), ("058", "protected"), ("059", "model_recovery"), ("060", "leaderboard"),
])
def test_all_challenge_entry_points_accept_a_local_model_double(challenge, key, tmp_path, request):
    if challenge in {"053", "060"}:
        request.getfixturevalue("vector_database")
    result = DEMOS[challenge](DemoModel(), tmp_path)
    assert key in result
    if challenge == "060":
        assert result["trials"][0]["evaluation"]["successful"]
        assert result["trials"][0]["details"]["recovery_success"]


def test_independent_numeric_check_rejects_details_missing_from_evidence():
    evidence = "Held-out test accuracy 100.0% on 30 rows. Latency 0.136 ms."
    narrative = "Accuracy was 100% on 30 rows from 150 samples with 3 classes."
    assert unsupported_numbers(narrative, evidence) == ["3", "150"]
