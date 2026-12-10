# Coordinates specialized agents and emits observed tool execution events.

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Literal, TypedDict
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, ValidationError

from evalarena.agents.agent_tools import check_overfitting, recommend_optimization
from evalarena.agents.memory import AgentMemory, PgVectorMemory, Scope
from evalarena.agents.model_work import measure_iris
from evalarena.agents.planning import Budget, Execution, Object, Operation, Plan, PlanExecutor, TaskRejected, TaskSpec
from evalarena.agents.security import PolicyError, SecurityGate, inspect_evidence, redact
from evalarena.agents.recovery import Recovery, RetryPolicy
from evalarena.agents.tool_executor import ToolExecutor
from evalarena.agents.tool_registry import ToolRegistry
from evalarena.agents.tool_schemas import EmptyArguments, OptimizationArguments, OverfittingArguments, StrictArguments
from evalarena.experiments.comparator import load_experiments, rank_models

Role = Literal["manager", "training", "evaluation", "optimization", "security", "reviewer"]
JSON = TypeAdapter(JsonValue)


class Message(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    sequence: int
    sender: Role
    recipient: Role
    kind: Literal["delegate", "result", "failure", "evidence", "review"]
    operation: str
    payload: JsonValue


class MessageLog:
    def __init__(self):
        self.messages: list[Message] = []
        self.lock = Lock()

    def send(self, sender: Role, recipient: Role, kind, operation: str, data: JsonValue) -> None:
        with self.lock:
            self.messages.append(Message(sequence=len(self.messages) + 1, sender=sender,
                                         recipient=recipient, kind=kind, operation=operation,
                                         payload=JSON.validate_python(data)))


@dataclass(frozen=True)
class AgentContext:
    private: AgentMemory | None
    shared_evidence: tuple[str, ...]


@dataclass(frozen=True)
class Capability:
    arguments: type[BaseModel]
    handler: Callable[[Object, AgentContext], JsonValue]
    parallel_safe: bool = False
    validate_output: Callable[[JsonValue], JsonValue] = JSON.validate_python


@dataclass(frozen=True)
class Specialist:
    role: Role
    capabilities: Mapping[str, Capability]


class AgentDirectory:
    def __init__(self):
        self.agents: dict[Role, Specialist] = {}
        self.owners: dict[str, tuple[Role, Capability]] = {}

    def register(self, agent: Specialist) -> None:
        if agent.role in self.agents or agent.role in ("manager", "reviewer"):
            raise ValueError(f"Role already assigned or reserved: {agent.role}")
        if agent.capabilities.keys() & self.owners.keys():
            raise ValueError("A capability already has an owner.")
        registered = Specialist(agent.role, dict(agent.capabilities))
        self.agents[agent.role] = registered
        self.owners.update({name: (agent.role, value) for name, value in registered.capabilities.items()})


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    accepted: bool
    findings: list[str]
    unavailable: list[str] = Field(default_factory=list)


class ReviewerAgent:
    """Reconcile model ranks and gap calculations against source evidence."""

    def review(self, execution: Execution) -> Review:
        issues = []
        unavailable = []
        if execution.status != "completed":
            issues.append(f"Plan status is {execution.status}.")
        evidence = {result.operation: result.value for result in execution.results.values()
                    if result.status == "succeeded" and isinstance(result.value, dict)}
        metrics, gap = evidence.get("measure"), evidence.get("assess_gap")
        if metrics and gap:
            independent = check_overfitting(metrics["training_accuracy"], metrics["testing_accuracy"])
            if independent != gap:
                issues.append("Overfitting assessment conflicts with measured accuracies.")
        ranked = evidence.get("rank_experiments")
        if ranked:
            rows = ranked["experiments"]
            highest = max((row["accuracy"] for row in rows), default=None)
            winners = sorted({row["model"] for row in rows if row["accuracy"] == highest})
            if ranked["best_models"] != winners:
                issues.append("Reported winning models conflict with the ranked evidence.")
            if not rows:
                unavailable.append("No comparable tracked experiments.")
        risk = evidence.get("hallucination")
        if risk and risk.get("status") in ("unavailable", "not_applicable"):
            unavailable.append(risk["reason"])
        return Review(accepted=not issues, findings=issues, unavailable=unavailable)


class TeamResult(BaseModel):
    execution: Execution
    review: Review
    messages: list[Message]


class WorkflowState(TypedDict, total=False):
    execution: Execution
    review: Review


@dataclass(frozen=True)
class ToolAttempt:
    call_id: UUID
    sequence_number: int
    attempt: int
    role: Role
    tool: str
    status: Literal["success", "failed", "rejected", "timeout"]
    duration_ms: float
    arguments: Object
    result: JsonValue = None
    error_type: str | None = None
    security_category: str | None = None


class ManagerAgent:
    """Delegate registered capabilities and send the resulting evidence to a reviewer."""

    def __init__(self, directory: AgentDirectory, *, reviewer: ReviewerAgent | None = None,
                 budget: Budget | None = None, store: PgVectorMemory | None = None,
                 shared_readers: frozenset[Role] = frozenset({"evaluation", "optimization"})):
        self.directory = directory
        self.reviewer = reviewer or ReviewerAgent()
        self.budget = budget
        self.store = store
        self.shared_readers = shared_readers

    def run(self, plan: Plan, *, session: str, engine: Literal["python", "langgraph"] = "python",
            shared_evidence: tuple[str, ...] = (), required: frozenset[str] = frozenset(),
            security: SecurityGate | None = None,
            deduplicate: bool = True,
            execute_plan: Callable[[PlanExecutor, Plan], Execution] | None = None,
            tool_observer: Callable[[ToolAttempt], None] | None = None,
            retry_operations: frozenset[str] = frozenset(),
            **execution_options) -> TeamResult:
        Scope(session=session)
        log = MessageLog()
        sequence_lock = Lock()
        sequence_number = 0

        def reserve_sequence() -> int:
            nonlocal sequence_number
            with sequence_lock:
                sequence_number += 1
                return sequence_number
        if security is not None:
            shared_evidence = tuple(
                inspected.content for item in shared_evidence
                if (inspected := inspect_evidence("memory", item)).content is not None
            )
        contexts = {
            role: AgentContext(
                AgentMemory(Scope(session=session, agent=role), self.store) if self.store else None,
                shared_evidence if role in self.shared_readers else (),
            )
            for role in self.directory.agents
        }
        for role in self.shared_readers & contexts.keys():
            if shared_evidence:
                log.send("manager", role, "evidence", "shared_memory", list(shared_evidence))

        def delegate(name: str, role: Role, capability: Capability) -> Operation:
            def handler(args: Object) -> JsonValue:
                call_id = uuid4() if tool_observer else None
                authorization_started = perf_counter()
                original_sequence = reserve_sequence() if tool_observer else 0
                try:
                    if security is not None:
                        security.authorize(role, name, args)
                    validated = capability.arguments.model_validate(args).model_dump(mode="json")
                except (PolicyError, ValidationError) as error:
                    if tool_observer:
                        tool_observer(ToolAttempt(
                            call_id, original_sequence, 1, role, name, "rejected",
                            (perf_counter() - authorization_started) * 1000, {},
                            error_type=type(error).__name__,
                            security_category=error.category if isinstance(error, PolicyError) else "argument_validation",
                        ))
                    log.send(role, "manager", "failure", name, {"type": type(error).__name__})
                    raise TaskRejected(type(error).__name__) from None
                log.send("manager", role, "delegate", name, redact(validated) if security else validated)
                context = contexts[role]
                attempt_number = 0

                def invoke():
                    nonlocal attempt_number
                    attempt_number += 1
                    sequence = original_sequence if attempt_number == 1 or not tool_observer else reserve_sequence()
                    started = perf_counter()
                    try:
                        result = capability.validate_output(capability.handler(validated, context))
                        json.dumps(result, allow_nan=False)
                        if security is not None:
                            result = security.protect_output(result)
                            if isinstance(result, dict) and result.get("quarantined"):
                                raise PolicyError("quarantined_output")
                    except Exception as error:
                        if tool_observer:
                            tool_observer(ToolAttempt(
                                call_id, sequence, attempt_number, role, name,
                                "timeout" if isinstance(error, TimeoutError) else "failed",
                                (perf_counter() - started) * 1000, redact(validated),
                                error_type=type(error).__name__,
                                security_category=error.category if isinstance(error, PolicyError) else None,
                            ))
                        log.send(role, "manager", "failure", name, {"type": type(error).__name__})
                        raise
                    if tool_observer:
                        tool_observer(ToolAttempt(
                            call_id, sequence, attempt_number, role, name, "success",
                            (perf_counter() - started) * 1000, redact(validated), redact(result),
                            security_category="allowed" if security else None,
                        ))
                    return result

                if name in retry_operations:
                    recovery = Recovery(RetryPolicy(attempts=2)).run(invoke, idempotent=True)
                    if recovery.status != "completed":
                        raise RuntimeError("Read-only capability failed after recovery")
                    value = recovery.value
                else:
                    value = invoke()
                log.send(role, "manager", "result", name, value)
                if context.private is not None:
                    try:
                        context.private.remember("episode", json.dumps(value)[:16000],
                                                 tags={"operation": name})
                    except Exception as error:
                        log.send(role, "manager", "failure", name, {"memory": type(error).__name__})
                return value
            return Operation(handler, parallel_safe=capability.parallel_safe, deduplicate=deduplicate)

        operations = {name: delegate(name, *owner) for name, owner in self.directory.owners.items()}

        def execute(state: WorkflowState) -> WorkflowState:
            executor = PlanExecutor(operations, self.budget, required=required)
            execution = (execute_plan(executor, plan) if execute_plan is not None
                         else executor.execute(plan, **execution_options))
            return {"execution": execution}

        def review(state: WorkflowState) -> WorkflowState:
            execution = state["execution"]
            log.send("manager", "reviewer", "evidence", "review", [
                task.model_dump(mode="json") for task in execution.results.values()
            ])
            report = self.reviewer.review(execution)
            log.send("reviewer", "manager", "review", "review", report.model_dump(mode="json"))
            return {"review": report}

        if engine == "python":
            state = execute({})
            state.update(review(state))
        elif engine == "langgraph":
            from langgraph.graph import END, START, StateGraph
            from langsmith import tracing_context

            graph = StateGraph(WorkflowState)
            graph.add_node("delegate", execute)
            graph.add_node("review", review)
            graph.add_edge(START, "delegate")
            graph.add_edge("delegate", "review")
            graph.add_edge("review", END)
            with tracing_context(enabled=False):
                state = graph.compile().invoke({"execution": None, "review": None},
                                               config={"recursion_limit": 6})
        else:
            raise ValueError("Unknown orchestration engine.")
        return TeamResult(execution=state["execution"], review=state["review"], messages=log.messages)


class DatasetArguments(StrictArguments):
    dataset: str = Field(default="Iris", min_length=1, max_length=80)


class TrainingArguments(StrictArguments):
    model_name: Literal["LogisticRegression", "DecisionTree", "RandomForest"] = "LogisticRegression"


class ClaimArguments(StrictArguments):
    claim: str = Field(default="", max_length=4000)
    evidence: str = Field(default="", max_length=12000)


def specialists(directory: str | Path = "experiments", *,
                assess_claim: Callable[[str, str], JsonValue] | None = None,
                load_experiment_records: Callable[[str], list[dict]] | None = None) -> AgentDirectory:
    """Build the default CPU-based engineering team from existing EvalArena tools."""
    def rank(args: Object, context: AgentContext) -> JsonValue:
        records = (load_experiment_records(args["dataset"]) if load_experiment_records
                   else load_experiments(directory))
        rows = [
            {key: row[key] for key in ("experiment_id", "model", "dataset", "accuracy")}
            for row in records
            if row.get("dataset") == args["dataset"] and type(row.get("accuracy")) in (int, float)
            and 0 <= row["accuracy"] <= 1
        ]
        ranked = rank_models(rows)
        winners = sorted({row["model"] for row in ranked if row["accuracy"] == ranked[0]["accuracy"]})
        top = ranked[:100]
        if top and len(top) < len(ranked):
            represented = {row["model"] for row in top}
            top.extend(next(row for row in ranked[100:] if row["model"] == winner)
                       for winner in winners if winner not in represented)
        return {"experiments": top, "best_models": winners, "dataset": args["dataset"]}

    def hallucination(args: Object, context: AgentContext) -> JsonValue:
        if not args["claim"]:
            return {"status": "not_applicable", "reason": "No generative claim was supplied."}
        if not args["evidence"] or assess_claim is None:
            return {"status": "unavailable", "reason": "A claim verifier and evidence are required."}
        return {"status": "assessed", "assessment": assess_claim(args["claim"], args["evidence"])}

    def audit(args: Object, context: AgentContext) -> JsonValue:
        registry = ToolRegistry()
        registry.register(check_overfitting, OverfittingArguments)
        report = ToolExecutor(registry).execute("check_overfitting", {"training_accuracy": "invalid"})
        return {"argument_validation_passed": report["error_type"] == "validation_error"}

    directory_of_agents = AgentDirectory()
    directory_of_agents.register(Specialist("training", {
        "measure": Capability(TrainingArguments, lambda args, _: measure_iris(**args)),
    }))
    directory_of_agents.register(Specialist("evaluation", {
        "rank_experiments": Capability(DatasetArguments, rank, True),
        "assess_gap": Capability(OverfittingArguments, lambda args, _: check_overfitting(**args), True),
        "hallucination": Capability(ClaimArguments, hallucination, True),
    }))
    directory_of_agents.register(Specialist("optimization", {
        "optimize": Capability(OptimizationArguments, lambda args, _: recommend_optimization(**args), True),
    }))
    directory_of_agents.register(Specialist("security", {"audit": Capability(EmptyArguments, audit, True)}))
    return directory_of_agents


def engineering_plan(dataset: str = "Iris") -> Plan:
    """Reference workflow with measured inputs and explicit data flow."""
    return Plan(tasks=[
        TaskSpec(id="rank", operation="rank_experiments", arguments={"dataset": dataset}),
        TaskSpec(id="measure", operation="measure"),
        TaskSpec(id="gap", operation="assess_gap", dependencies=("measure",), arguments={
            "training_accuracy": {"$ref": "measure.training_accuracy"},
            "testing_accuracy": {"$ref": "measure.testing_accuracy"},
        }),
        TaskSpec(id="optimize", operation="optimize", dependencies=("measure",),
                 arguments={"latency_ms": {"$ref": "measure.inference_latency_ms"}}),
        TaskSpec(id="hallucination", operation="hallucination"),
        TaskSpec(id="audit", operation="audit"),
    ])
