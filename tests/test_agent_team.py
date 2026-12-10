from uuid import uuid4

import pytest

from evalarena.agents.memory import PgVectorMemory, Scope
from evalarena.agents.planning import Operation, Plan, PlanExecutor, TaskSpec
from evalarena.agents.security import SecurityGate
from evalarena.agents.team import (
    AgentDirectory, Capability, ManagerAgent, ReviewerAgent, Specialist, engineering_plan, specialists,
)
from evalarena.agents.tool_schemas import EmptyArguments
from evalarena.api.security_context import worker_owner
from evalarena.experiments.experiment_tracker import save_experiment


@pytest.mark.parametrize("engine", ["python", "langgraph"])
def test_real_specialists_and_serialized_messages(tmp_path, monkeypatch, engine):
    monkeypatch.chdir(tmp_path)
    save_experiment("Tree", "Iris", 0.9, {})
    save_experiment("Forest", "Iris", 0.95, {})
    team = ManagerAgent(specialists()).run(engineering_plan(), session="demo", engine=engine)
    assert team.execution.status == "completed"
    assert team.review.accepted
    assert team.execution.results["rank"].value["best_models"] == ["Forest"]
    assert team.execution.results["measure"].value["provenance"] == "measured_local"
    assert team.execution.results["audit"].value["argument_validation_passed"]
    assert {message.sender for message in team.messages} == {
        "manager", "training", "evaluation", "optimization", "security", "reviewer",
    }
    assert [message.sequence for message in team.messages] == list(range(1, len(team.messages) + 1))


@pytest.mark.parametrize("engine", ["python", "langgraph"])
def test_private_memory_and_shared_read_policy(vector_collection, engine):
    store = PgVectorMemory(lambda texts: [[1.0, 2.0] for _ in texts], model="team-test", collection=vector_collection)
    directory = AgentDirectory()
    for role in ("evaluation", "security"):
        directory.register(Specialist(role, {
            role: Capability(EmptyArguments, lambda args, ctx: list(ctx.shared_evidence)),
        }))
    plan = Plan(tasks=[TaskSpec(id=role, operation=role) for role in ("evaluation", "security")])
    with worker_owner(uuid4()):
        report = ManagerAgent(directory, store=store).run(
            plan, session="session", engine=engine, shared_evidence=("one",),
        )
        assert len(store.records(Scope(session="session", agent="evaluation"))) == 1
        assert not store.records(Scope(session="other", agent="evaluation"))
    assert report.execution.results["evaluation"].value == ["one"]
    assert report.execution.results["security"].value == []
    assert not store.records(Scope(session="session", agent="evaluation"))


def test_failed_specialist_and_conflicting_report_are_rejected():
    directory = AgentDirectory()
    agent = Specialist("training", {"measure": Capability(EmptyArguments, lambda args, ctx: 1 / 0)})
    directory.register(agent)
    with pytest.raises(ValueError, match="already"):
        directory.register(agent)
    report = ManagerAgent(directory).run(Plan(tasks=[TaskSpec(id="measure", operation="measure")]),
                                         session="failure")
    assert not report.review.accepted
    assert any(message.kind == "failure" for message in report.messages)

    plan = Plan(tasks=[TaskSpec(id="a", operation="measure"), TaskSpec(id="b", operation="assess_gap")])
    report = PlanExecutor({
        "measure": Operation(lambda _: {"training_accuracy": 0.99, "testing_accuracy": 0.7}),
        "assess_gap": Operation(lambda _: {"overfitting": False}),
    }).execute(plan)
    assert not ReviewerAgent().review(report).accepted


def test_policy_denial_never_starts_a_specialist(tmp_path):
    directory = AgentDirectory()
    directory.register(Specialist("training", {
        "measure": Capability(EmptyArguments, lambda args, ctx: pytest.fail("unauthorized handler ran")),
    }))
    result = ManagerAgent(directory).run(
        Plan(tasks=[TaskSpec(id="measure", operation="measure")]),
        session="denied", security=SecurityGate({}, root=tmp_path),
    )
    step = result.execution.results["measure"]
    assert step.rejected and not step.executed
    assert not result.review.accepted
