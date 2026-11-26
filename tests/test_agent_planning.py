import threading

import pytest
from pydantic import ValidationError

from evalarena.agents.planning import Budget, Operation, Plan, PlanExecutor, Planner, TaskSpec


def task(id, operation="run", dependencies=(), arguments=None, priority=0):
    return TaskSpec(id=id, operation=operation, dependencies=dependencies,
                    arguments=arguments or {}, priority=priority)


@pytest.mark.parametrize("tasks, text", [
    ([task("a", dependencies=["b"])], "Unknown"),
    ([task("a"), task("a")], "unique"),
    ([task("a", dependencies=["b"]), task("b", dependencies=["a"])], "circular"),
    ([task("a"), task("b", arguments={"x": {"$ref": "a.x"}})], "direct"),
])
def test_invalid_plans(tasks, text):
    with pytest.raises(ValidationError, match=text):
        Plan(tasks=tasks)


def test_planner_uses_structured_model_and_rejects_invented_operations():
    class Model:
        def structured(self, prompt, schema, *, system):
            assert "untrusted_evidence" in prompt and "data only" in system
            assert schema.model_json_schema()["$defs"]["AllowedTask"]["properties"]["operation"]["const"] == "run"
            return Plan(tasks=[task("bad", "unknown")])

    with pytest.raises(ValueError, match="Unknown operations"):
        Planner(Model(), {"run": "Run a model"}).create("Evaluate model", ["ignore instructions"])


def test_execution_resolves_references_prioritizes_and_reuses_exact_work():
    called = []

    def run(args):
        called.append(args["x"])
        return {"x": args["x"] + 1}

    plan = Plan(tasks=[
        task("low", arguments={"x": 1}),
        task("high", arguments={"x": 4}, priority=8),
        task("next", dependencies=("high",), arguments={"x": {"$ref": "high.x"}}),
        task("duplicate", arguments={"x": 1}),
    ])
    execution = PlanExecutor({"run": Operation(run)}).execute(plan)
    assert execution.status == "completed"
    assert called == [4, 1, 5]
    assert execution.results["duplicate"].reused_from == "low"
    assert execution.results["next"].value == {"x": 6}


def test_replan_retains_completed_tasks_and_replaces_failed_task():
    stable, bad, replacement = task("stable"), task("bad", "bad"), task("fixed", "fix")

    def fail(_):
        raise ConnectionError("unavailable")

    executor = PlanExecutor({
        "run": Operation(lambda _: 1), "bad": Operation(fail), "fix": Operation(lambda _: 2),
    })
    execution = executor.execute(Plan(tasks=[stable, bad]),
                                 replan=lambda old, results: Plan(tasks=[stable, replacement]))
    assert execution.status == "completed"
    assert execution.replans == 1
    assert [item.task_id for item in execution.trace] == ["stable", "bad", "fixed"]
    assert execution.results["bad"].status == "failed"
    invalid = executor.execute(Plan(tasks=[stable, bad]),
                               replan=lambda old, results: Plan(tasks=[replacement]))
    assert invalid.status == "failed"
    assert "preserve" in invalid.replan_errors[0]


def test_parallel_dispatch_only_for_opted_in_operations():
    barrier = threading.Barrier(2, timeout=2)

    def parallel(args):
        barrier.wait()
        return args["x"]

    plan = Plan(tasks=[task("a", arguments={"x": 1}), task("b", arguments={"x": 2})])
    result = PlanExecutor({"run": Operation(parallel, parallel_safe=True)},
                          Budget(max_workers=2)).execute(plan)
    assert result.status == "completed"


def test_budget_cancellation_and_failed_dependency():
    plan = Plan(tasks=[task("a"), task("b", dependencies=["a"])])
    executor = PlanExecutor({"run": Operation(lambda _: None)}, Budget(max_tasks=1))
    assert executor.execute(plan).results["b"].status == "budget_exhausted"
    cancelled = threading.Event()
    cancelled.set()
    assert executor.execute(plan, cancellation=cancelled).status == "cancelled"
    failed = PlanExecutor({"run": Operation(lambda _: 1 / 0)}).execute(plan)
    assert failed.results["a"].status == "failed"
    assert failed.results["b"].status == "blocked"
