import json

import pytest

from scripts.try_base_agent import (
    EVALUATION_TOOLS,
    ModelEvaluationAgent,
    print_final_report,
)


def test_evaluation_rejects_duplicate_tools_and_early_finish():
    actions = iter([
        {"action": "finish", "answer": "Too soon"},
        {"action": "tool", "tool": "get_model_metrics", "arguments": {}},
        {"action": "tool", "tool": "get_model_metrics", "arguments": {}},
        {"action": "tool", "tool": "recommend_optimization", "arguments": {}},
        {"action": "tool", "tool": "check_overfitting", "arguments": {}},
        {"action": "finish", "answer": "Evaluation complete"},
    ])
    allowed_by_step = []

    def llm(prompt, allowed_tools):
        allowed_by_step.append(allowed_tools)
        return json.dumps(next(actions))

    agent = ModelEvaluationAgent(llm=llm, tools=EVALUATION_TOOLS)
    result = agent.run("Evaluate the model")
    assert result["status"] == "completed"
    assert result["answer"] == "Evaluation complete"
    assert result["errors"] == 2
    assert allowed_by_step == [
        ("get_model_metrics",),
        ("get_model_metrics",),
        ("check_overfitting", "recommend_optimization"),
        ("check_overfitting", "recommend_optimization"),
        ("check_overfitting",),
        (),
    ]
    assert [
        (entry["tool"], entry["arguments"])
        for entry in result["history"]
        if entry["status"] == "success"
    ] == [
        ("get_model_metrics", {}),
        ("recommend_optimization", {"latency_ms": 120}),
        ("check_overfitting", {"training_accuracy": 0.98, "testing_accuracy": 0.82}),
    ]


@pytest.mark.parametrize(
    ("max_steps", "coverage"),
    [(2, "FAILED"), (3, "PASSED")],
)
def test_report_checks_tool_coverage_without_a_final_answer(
    max_steps, coverage, capsys
):
    def llm(prompt, allowed_tools):
        return json.dumps({
            "action": "tool",
            "tool": allowed_tools[0],
            "arguments": {},
        })

    agent = ModelEvaluationAgent(
        llm=llm, tools=EVALUATION_TOOLS, max_steps=max_steps
    )
    result = agent.run("Evaluate the model")
    print_final_report(result)

    output = capsys.readouterr().out
    assert f"Required tool coverage: {coverage}" in output
    assert "Final answer: MISSING" in output
