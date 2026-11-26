from threading import Event

from hypothesis import given, settings, strategies as st

from evalarena.agents.agent_tools import check_overfitting
from evalarena.agents.timed_runner import TimedRunner
from evalarena.agents.tool_executor import ToolExecutor
from evalarena.agents.tool_registry import ToolRegistry
from evalarena.agents.tool_schemas import EmptyArguments, OverfittingArguments
from evalarena.benchmarking.tool_reliability import controlled_reliability, latency_summary


@settings(database=None, max_examples=28)
@given(st.floats(min_value=0, max_value=1), st.floats(min_value=0, max_value=1))
def test_gap_contract_keeps_in_range_numbers_real(training, testing):
    registry = ToolRegistry()
    registry.register(check_overfitting, OverfittingArguments)
    executor = ToolExecutor(registry)
    report = executor.execute("check_overfitting", {"training_accuracy": training, "testing_accuracy": testing})
    assert report["executed"] and report["status"] == "success"
    assert report["result"]["accuracy_gap"] == round(training - testing, 4)


@settings(database=None, max_examples=22)
@given(st.one_of(st.none(), st.text(), st.booleans(), st.floats(min_value=1.01, max_value=10)))
def test_invalid_input_never_invokes_tool(training):
    registry = ToolRegistry()
    registry.register(check_overfitting, OverfittingArguments)
    report = ToolExecutor(registry).execute("check_overfitting", {
        "training_accuracy": training, "testing_accuracy": 0.5,
    })
    assert report["category"] == "argument_validation" and not report["executed"]


def test_timeout_occupies_capacity_until_worker_finishes():
    release = Event()
    completed = Event()

    def slow():
        release.wait(3)
        completed.set()
        return None

    registry = ToolRegistry()
    registry.register(slow, EmptyArguments)
    runner = TimedRunner(workers=1)
    executor = ToolExecutor(registry, runner=runner)
    try:
        report = executor.execute("slow", {}, timeout=0.08)
        assert report["category"] == "timeout" and report["executed"]
        assert not completed.is_set()
        assert executor.execute("slow", {}, timeout=0.08)["category"] == "capacity"
    finally:
        release.set()
        runner.close()
    assert completed.is_set()


def test_controlled_fault_report_and_small_sample_latency():
    report = controlled_reliability()
    assert report["reliability_score"] == 1
    assert report["rejected_requests"] == 4
    assert report["error_categories"]["serialization"] == 1
    assert report["error_categories"]["timeout"] == 1
    assert latency_summary([4])["p99"] == 4
    assert latency_summary([])["p99"] is None
