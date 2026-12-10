
import pytest

from evalarena.agents.tool_registry import ToolRegistry
from evalarena.agents.tool_executor import ToolExecutor

from evalarena.agents.tool_schemas import (
    EmptyArguments,
    OverfittingArguments,
    OptimizationArguments,
    CompareModelsArguments,
)

from evalarena.agents.agent_tools import (
    get_model_metrics,
    check_overfitting,
    recommend_optimization,
    compare_models,
)


@pytest.fixture
def executor():

    registry = ToolRegistry()

    registry.register(
        get_model_metrics,
        EmptyArguments,
    )

    registry.register(
        check_overfitting,
        OverfittingArguments,
    )

    registry.register(
        recommend_optimization,
        OptimizationArguments,
    )

    registry.register(
        compare_models,
        CompareModelsArguments,
    )

    return ToolExecutor(registry)


def test_successful_execution(executor):

    report = executor.execute(
        "get_model_metrics",
        {},
    )

    assert report["status"] == "success"
    assert report["error"] is None


def test_overfitting_execution(executor):

    report = executor.execute(
        "check_overfitting",
        {
            "training_accuracy": 0.98,
            "testing_accuracy": 0.82,
        },
    )

    assert report["status"] == "success"

    assert report["result"]["overfitting"] is True


def test_unknown_tool(executor):

    report = executor.execute(
        "unknown",
        {},
    )

    assert report["status"] == "failed"


def test_missing_arguments(executor):

    report = executor.execute(
        "check_overfitting",
        {},
    )

    assert report["status"] == "failed"

    assert report["error_type"] == "validation_error"


@pytest.mark.parametrize(
    "accuracy",
    [
        -0.1,
        1.5,
        "excellent",
        "0.98",
        True,
        None,
        float("nan"),
        float("inf"),
    ],
)
def test_invalid_accuracy(executor, accuracy):

    report = executor.execute(
        "check_overfitting",
        {
            "training_accuracy": accuracy,
            "testing_accuracy": 0.82,
        },
    )

    assert report["status"] == "failed"


def test_unexpected_argument(executor):

    report = executor.execute(
        "get_model_metrics",
        {"unexpected": True},
    )

    assert report["status"] == "failed"


def test_invalid_argument_container(executor):

    report = executor.execute(
        "get_model_metrics",
        [],
    )

    assert report["status"] == "failed"


def test_negative_latency(executor):

    report = executor.execute(
        "recommend_optimization",
        {"latency_ms": -10},
    )

    assert report["status"] == "failed"


def test_compare_models(executor):

    report = executor.execute(
        "compare_models",
        {
            "model_a": "RandomForest",
            "accuracy_a": 0.95,
            "model_b": "DecisionTree",
            "accuracy_b": 0.85,
        },
    )

    assert report["status"] == "success"

    assert report["result"]["winner"] == "RandomForest"

    assert report["result"]["accuracy_difference"] == 0.10


def test_model_comparison_tie(executor):

    report = executor.execute(
        "compare_models",
        {
            "model_a": "A",
            "accuracy_a": 0.90,
            "model_b": "B",
            "accuracy_b": 0.90,
        },
    )

    assert report["result"]["winner"] == "Tie"


def test_execution_latency(executor):

    report = executor.execute(
        "get_model_metrics",
        {},
    )

    assert report["latency_ms"] >= 0


def test_execution_history(executor):

    executor.execute("get_model_metrics", {})
    executor.execute("unknown", {})

    assert len(executor.history) == 2


def test_execution_stats(executor):

    executor.execute("get_model_metrics", {})
    executor.execute("get_model_metrics", {})
    executor.execute("unknown", {})

    stats = executor.get_stats()

    assert stats["total_calls"] == 3
    assert stats["successful_calls"] == 2
    assert stats["failed_calls"] == 1

    assert stats["success_rate"] == pytest.approx(
        2 / 3
    )


def test_empty_stats(executor):

    stats = executor.get_stats()

    assert stats["total_calls"] == 0
    assert stats["success_rate"] == 0


def test_clear_history(executor):

    executor.execute("get_model_metrics", {})

    executor.clear_history()

    assert executor.history == []


def test_tool_runtime_failure():

    def broken_tool():
        raise RuntimeError("Tool crashed.")

    registry = ToolRegistry()

    registry.register(
        broken_tool,
        EmptyArguments,
    )

    executor = ToolExecutor(registry)

    report = executor.execute("broken_tool", {})

    assert report["status"] == "failed"

    assert report["error_type"] == "RuntimeError"


def test_non_serializable_result():

    def invalid_tool():
        return object()

    registry = ToolRegistry()

    registry.register(
        invalid_tool,
        EmptyArguments,
    )

    executor = ToolExecutor(registry)

    report = executor.execute("invalid_tool", {})

    assert report["status"] == "failed"


def test_invalid_arguments_prevent_execution():

    calls = []

    def protected_tool(
        training_accuracy,
        testing_accuracy,
    ):

        calls.append(True)

        return {}

    registry = ToolRegistry()

    registry.register(
        protected_tool,
        OverfittingArguments,
    )

    executor = ToolExecutor(registry)

    executor.execute(
        "protected_tool",
        {
            "training_accuracy": 2,
            "testing_accuracy": 0.8,
        },
    )

    assert calls == []
