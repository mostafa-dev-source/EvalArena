from contextlib import closing
import sqlite3
from threading import Event

import pytest
from pydantic import BaseModel

from evalarena.agents.planning import Operation, Plan, PlanExecutor, TaskSpec
from evalarena.agents.recovery import (
    AmbiguousExecution, CheckpointStore, CircuitBreaker, CorruptCheckpoint,
    Recovery, RetryPolicy, local_model_recovery, run_checkpointed,
)


def test_idempotent_retry_preserves_bounded_exponential_backoff():
    tries = []
    waits = []

    def operation():
        tries.append(1)
        if len(tries) < 3:
            raise ConnectionError("controlled")
        return {"ok": True}

    recovery = Recovery(RetryPolicy(attempts=4, base_delay=0.1, max_delay=0.15), delay=waits.append)
    result = recovery.run(operation, idempotent=True)
    assert result.status == "completed" and result.attempts == 3
    assert waits == [0.1, 0.15]


def test_non_idempotent_failure_is_not_retried_or_replaced():
    def offline():
        raise ConnectionError("controlled")

    result = Recovery().run(offline, fallback=lambda: pytest.fail("unsafe fallback"))
    assert result.attempts == 1 and result.status == "failed"


def test_circuit_opens_and_allows_one_recovery_probe():
    now = [0]
    circuit = CircuitBreaker(failures=1, cooldown=2, clock=lambda: now[0])
    assert circuit.admit()
    circuit.finish(False)
    assert not circuit.admit()
    now[0] = 2
    assert circuit.admit() and not circuit.admit()
    circuit.finish(True)
    assert circuit.admit()


def test_waiting_timeout_is_ambiguous_and_prevents_duplicate_execution():
    release = Event()
    recovery = Recovery(RetryPolicy(timeout=0.06))
    try:
        result = recovery.run(lambda: release.wait(2), idempotent=True,
                              fallback=lambda: pytest.fail("work may be running"))
        assert result.status == "ambiguous" and result.attempts == 1
    finally:
        release.set()
        recovery.close()


def test_model_invalid_output_then_fallback():
    class Response(BaseModel):
        answer: str

    class Primary:
        model = "invalid"

        def structured(self, prompt, schema):
            return schema.model_validate_json("{}")

    class Fallback:
        model = "fallback"

        def structured(self, prompt, schema):
            return schema(answer="Using observed data.")

    report = local_model_recovery([Primary(), Fallback()], "Analyze the observations", Response,
                                  Recovery(RetryPolicy(attempts=2, base_delay=0)))
    assert report.status == "degraded"
    assert report.value["model"] == "fallback"
    assert any(event.failure == "invalid_model_output" for event in report.events)


def test_checkpoint_resume_completed_tasks_and_detect_corruption(tmp_path):
    cancel = Event()
    calls = []

    def first(_):
        calls.append("first")
        cancel.set()
        return 7

    def second(args):
        calls.append("second")
        return args["value"]

    plan = Plan(tasks=[TaskSpec(id="a", operation="first"), TaskSpec(
        id="b", operation="second", dependencies=["a"], arguments={"value": {"$ref": "a"}},
    )])
    executor = PlanExecutor({"first": Operation(first), "second": Operation(second)})
    database = tmp_path / "runs.sqlite3"
    store = CheckpointStore(database)
    partial = run_checkpointed(executor, plan, store, "workflow", cancellation=cancel)
    assert partial.status == "cancelled"
    resumed = run_checkpointed(executor, plan, CheckpointStore(database), "workflow")
    assert resumed.status == "completed" and resumed.results["b"].value == 7
    assert calls == ["first", "second"]
    with closing(sqlite3.connect(database)) as db, db:
        db.execute("update checkpoint set digest = 'broken'")
    with pytest.raises(CorruptCheckpoint):
        store.load("workflow")


def test_inflight_claim_does_not_replay_after_interruption(tmp_path):
    store = CheckpointStore(tmp_path / "runs.sqlite3")
    with pytest.raises(KeyboardInterrupt):
        def crash():
            raise KeyboardInterrupt
        store.once("uncertain", crash)
    with pytest.raises(AmbiguousExecution):
        store.once("uncertain", lambda: pytest.fail("replayed"))
    assert store.once("completed", lambda: {"yes": 1}) == {"yes": 1}
    assert store.once("completed", lambda: pytest.fail("replayed")) == {"yes": 1}
