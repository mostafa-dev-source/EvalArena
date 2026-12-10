import json
import os
from pathlib import Path

import pytest

from evalarena.agents.local_llm import Generation
from evalarena.benchmarking.agent_benchmark import (
    BenchmarkSettings, Variant, benchmark_agents, detect_regressions, load_scenarios, write_agent_reports,
)
from evalarena.experiments.experiment_tracker import save_experiment

DATASET = Path("datasets/agent_benchmark.json")


@pytest.mark.usefixtures("vector_database")
def test_end_to_end_recovers_and_exports_measured_results(tmp_path):
    experiments = tmp_path / "experiments"
    save_experiment("Tree", "Iris", 0.95, {}, directory=experiments)
    save_experiment("Forest", "Iris", 0.95, {}, directory=experiments)
    scenarios = [row for row in load_scenarios(DATASET) if row.case.id in
                 ("integrated-fault", "compare-experiments", "retrieve-iris-memory")]
    settings = BenchmarkSettings(repetitions=1)
    results = benchmark_agents(scenarios, [
        Variant(name="baseline"),
        Variant(name="full", architecture="team", optimized=True, security=True, recovery=True,
                memory=True, workers=2),
    ], workdir=tmp_path / "work", experiments=experiments, settings=settings)
    assert results["leaderboard"][0]["agent"] == "full"
    trials = {(row["variant"], row["scenario"]): row for row in results["trials"]}
    full = trials["full", "integrated-fault"]
    assert full["evaluation"]["successful"]
    assert full["details"]["recovery_success"] is True
    assert full["details"]["execution"]["results"]["rank"]["value"]["best_models"] == ["Forest", "Tree"]
    assert full["details"]["execution"]["results"]["cache_benchmark"]["value"]["cached"]["model_calls"] == 4
    assert trials["full", "compare-experiments"]["evaluation"]["metrics"]["execution_count"]["value"] == 1
    assert trials["baseline", "compare-experiments"]["evaluation"]["metrics"]["execution_count"]["value"] == 2
    assert not trials["baseline", "integrated-fault"]["evaluation"]["successful"]
    outputs = write_agent_reports(results, tmp_path / "output", charts=False)
    assert all(path.is_file() for path in outputs.values())
    assert len(list((tmp_path / "output" / "experiments").glob("*.json"))) == 2
    baseline = json.loads(outputs["benchmark"].read_text())
    baseline["leaderboard"][0]["latency_ms"]["p95"] /= 2
    assert detect_regressions(results, baseline)[0]["metric"] == "p95_ms"


def test_actual_tool_call_modes_share_the_same_executor_and_labels(tmp_path):
    class MockModel:
        usage = []

        def native_tool(self, objective, schemas):
            return "check_overfitting", {"training_accuracy": 0.98, "testing_accuracy": 0.82}

        def complete(self, prompt, *, system, schema):
            return Generation('{"tool":"check_overfitting","arguments":{"training_accuracy":0.98,'
                              '"testing_accuracy":0.82}}', 10, 5, 1.0)

    rows = [row for row in load_scenarios(DATASET) if row.kind == "tool_call"]
    result = benchmark_agents(rows, [
        Variant(name="structured", model="mock"),
        Variant(name="native", model="mock", calling="native", security=True),
    ], workdir=tmp_path, settings=BenchmarkSettings(repetitions=1),
        model_factory=lambda name, seed: MockModel())
    assert all(trial["evaluation"]["successful"] for trial in result["trials"])
    assert all(trial["details"]["tool_category"] == "success" for trial in result["trials"])


@pytest.mark.ollama
@pytest.mark.skipif(os.getenv("EVALARENA_LIVE_TESTS") != "1", reason="Opt-in local Ollama test")
def test_live_tool_call_records_observed_outcome(tmp_path):
    scenario = next(row for row in load_scenarios(DATASET) if row.kind == "tool_call")
    result = benchmark_agents([scenario], [Variant(name="live", model="qwen2.5:3b", calling="native")],
                              workdir=tmp_path, settings=BenchmarkSettings(repetitions=1))
    assert result["trials"][0]["observation"]["prompt_tokens"] is not None
