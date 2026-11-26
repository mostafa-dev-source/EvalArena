import pytest

from evalarena.evaluation.agent_evaluator import (
    AgentEvaluator, Observation, Scoring, compare_runs, load_cases, longest_trajectory,
)


def test_human_labels_and_independent_completion():
    labeled = load_cases("datasets/agent_evaluations.json")
    reports = [AgentEvaluator().evaluate(item.case, item.observation) for item in labeled]
    assert [report.successful for report in reports] == [True, False, False]
    assert reports[1].metrics["tool_execution_success"].value == 1
    assert reports[1].metrics["premature_termination"].value == 1
    assert reports[-1].metrics["tool_execution_success"].source == "unavailable"
    assert reports[-1].metrics["execution_count"].value == 0
    assert compare_runs({"a": reports, "b": [reports[0]]})[0]["agent"] == "b"


def test_judge_errors_unavailable_and_claim_results_estimated():
    item = load_cases("datasets/agent_evaluations.json")[0]
    evaluator = AgentEvaluator(judge=lambda _: "invalid", verify_claim=lambda a, e: {"status": "Contradicted"})
    report = evaluator.evaluate(item.case, item.observation)
    assert report.metrics["judge_correctness"].value is None
    assert report.metrics["hallucination_rate"].value == 1
    assert report.metrics["hallucination_rate"].source == "estimate"


def test_arguments_duplicates_and_missing_answer():
    item = load_cases("datasets/agent_evaluations.json")[0]
    call = item.observation.calls[0].model_copy(update={"arguments": {"training_accuracy": 0.7}})
    report = AgentEvaluator().evaluate(
        item.case, Observation(status="completed", calls=[call, call], prompt_tokens=10),
    )
    assert report.metrics["argument_accuracy"].value == 0
    assert report.metrics["repeated_actions"].value == 1
    assert report.metrics["prompt_tokens"].source == "measured"
    assert not report.completed


def test_parallel_trajectory_still_requires_each_expected_operation():
    expected = ["load", "left", "right"]
    parallel = [{"left", "right"}]
    assert longest_trajectory(expected, ["load", "right", "left"], parallel) == 1
    assert longest_trajectory(expected, ["load", "left", "left"], parallel) == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="normalized"):
        Scoring(weights={"latency_ms": 1})
