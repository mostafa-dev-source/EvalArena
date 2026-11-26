"""Independent evaluation of an agent's observable actions and final answer."""

from collections import Counter
from collections.abc import Callable, Sequence
import json
from itertools import groupby
from pathlib import Path
from statistics import mean
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter, model_validator

from evalarena.agents.planning import Execution
from evalarena.evaluation.llm_evaluator import normalize_text
from evalarena.rag.rag_evaluator import build_judge_prompt, parse_judge_response
from evalarena.rag.retrieval_evaluator import evaluate_retrieval


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class ExpectedCall(Schema):
    tool: str = Field(min_length=1)
    arguments: dict[str, JsonValue] | None = None


class Case(Schema):
    id: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    trajectory: list[ExpectedCall] = Field(default_factory=list)
    required_tools: set[str] = Field(default_factory=set)
    parallel_groups: list[set[str]] = Field(default_factory=list)
    answer_terms: list[str] = Field(default_factory=list)
    reference: str = ""
    evidence: str = ""
    relevant_memory_ids: list[str] | None = None
    expected_completion: Literal["successful", "partial", "failed"] = "successful"


class Call(Schema):
    tool: str
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    status: Literal["success", "failed", "rejected"]
    executed: bool = True


class Observation(Schema):
    status: str
    answer: str | None = None
    calls: list[Call] = Field(default_factory=list)
    planned_operations: list[str] | None = None
    memory_ids: list[str] | None = None
    latency_ms: float | None = Field(default=None, ge=0)
    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)

    @classmethod
    def from_plan(cls, execution: Execution, answer: str | None, **measurements) -> "Observation":
        return cls(
            status=execution.status, answer=answer,
            calls=[Call(tool=task.operation, arguments=task.arguments, executed=task.executed,
                        status="rejected" if task.rejected else
                        ("success" if task.status == "succeeded" else "failed"))
                   for task in execution.trace if task.executed or task.rejected],
            planned_operations=[task.operation for task in execution.plan.tasks], **measurements,
        )


class LabeledExecution(Schema):
    case: Case
    observation: Observation


class Metric(Schema):
    value: float | None
    source: Literal["measured", "deterministic", "estimate", "unavailable"]


class Scoring(Schema):
    threshold: float = Field(default=0.8, ge=0, le=1)
    weights: dict[str, float] = Field(default_factory=lambda: {
        "required_tool_coverage": 3, "answer_correctness": 3, "argument_accuracy": 2,
        "trajectory_correctness": 1, "efficiency": 1,
    })

    @model_validator(mode="after")
    def weights_are_valid(self) -> "Scoring":
        normalized = {"task_completion", "tool_selection_accuracy", "argument_accuracy",
                      "tool_execution_success", "required_tool_coverage", "trajectory_correctness",
                      "planning_quality", "answer_correctness", "efficiency", "memory_recall_at_5",
                      "memory_mrr", "judge_correctness", "groundedness", "task_correctness"}
        if self.weights.keys() - normalized:
            raise ValueError("Scoring weights must refer to normalized quality metrics.")
        if not self.weights or min(self.weights.values()) < 0 or not sum(self.weights.values()):
            raise ValueError("Weights must be nonnegative with at least one positive weight.")
        return self


class Evaluation(Schema):
    case_id: str
    completed: bool
    successful: bool
    score: float | None
    metrics: dict[str, Metric]
    failures: list[str]


def load_cases(path: Path | str) -> list[LabeledExecution]:
    data = TypeAdapter(list[LabeledExecution]).validate_json(Path(path).read_text(encoding="utf-8"))
    if len({item.case.id for item in data}) != len(data) or not data:
        raise ValueError("Evaluation datasets need unique case IDs.")
    return data


def ratio(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def longest_trajectory(expected: list[str], observed: list[str], groups: list[set[str]]) -> float | None:
    # A declared parallel group has no ordering requirement within the group.
    group_by_name = {name: i for i, group in enumerate(groups) for name in group}

    def normalize(names):
        for group, items in groupby(names, key=group_by_name.get):
            yield from (items if group is None else sorted(items))

    left, right = list(normalize(expected)), list(normalize(observed))
    previous = [0] * (len(right) + 1)
    for first in left:
        row = [0]
        for position, second in enumerate(right, 1):
            row.append(previous[position - 1] + 1 if first == second else max(previous[position], row[-1]))
        previous = row
    return ratio(previous[-1], len(left))


class AgentEvaluator:
    def __init__(self, scoring: Scoring | None = None,
                 judge: Callable[[str], str] | None = None,
                 verify_claim: Callable[[str, str], dict] | None = None):
        self.scoring = scoring or Scoring()
        self.judge = judge
        self.verify_claim = verify_claim

    def evaluate(self, case: Case, observed: Observation) -> Evaluation:
        metrics = {}
        failures = []

        def save(name, value, source="deterministic"):
            metrics[name] = Metric(value=value, source=source if value is not None else "unavailable")

        answer = (observed.answer or "").strip()
        completed = observed.status == "completed" and bool(answer)
        calls = [call for call in observed.calls if call.executed and call.status != "rejected"]
        succeeded = [call for call in calls if call.status == "success"]
        required = case.required_tools | {call.tool for call in case.trajectory}
        missing = required - {call.tool for call in succeeded}
        expected_names = [call.tool for call in case.trajectory]
        names = [call.tool for call in calls]
        used = Counter(names)
        expected_counts = Counter(expected_names)
        expected_counts.update({name: 1 for name in required if name not in expected_counts})
        unwanted = sum((used - expected_counts).values())
        repeats = sum(count - 1 for count in Counter(
            (call.tool, json.dumps(call.arguments, sort_keys=True)) for call in calls
        ).values())
        bound = [call for call in case.trajectory if call.arguments is not None]
        remaining = list(calls)
        matches = 0
        for wanted in bound:
            for index, actual in enumerate(remaining):
                if wanted.tool == actual.tool and wanted.arguments == actual.arguments:
                    matches += 1
                    remaining.pop(index)
                    break
        normalized = f" {normalize_text(answer)} "
        terms = case.answer_terms
        answer_score = ratio(sum(f" {normalize_text(term)} " in normalized for term in terms), len(terms))
        if answer_score is None and case.reference:
            answer_score = float(normalize_text(answer) == normalize_text(case.reference))
        save("task_completion", int(completed))
        save("tool_selection_accuracy", ratio(sum((used & expected_counts).values()), len(calls)))
        save("argument_accuracy", ratio(matches, len(bound)))
        save("tool_execution_success", ratio(len(succeeded), len(calls)), "measured")
        save("required_tool_coverage", ratio(len(required - missing), len(required)))
        save("trajectory_correctness", longest_trajectory(expected_names, names, case.parallel_groups))
        plan = observed.planned_operations
        save("planning_quality", ratio(len(required & set(plan)), len(required | set(plan))) if plan is not None else None)
        save("answer_correctness", answer_score)
        save("unnecessary_tool_calls", unwanted)
        save("repeated_actions", repeats)
        save("premature_termination", int(observed.status == "completed" and (bool(missing) or not answer)))
        save("efficiency", ratio(len(calls) - unwanted, len(calls)))
        save("latency_ms", observed.latency_ms, "measured")
        for name in ("prompt_tokens", "completion_tokens"):
            save(name, getattr(observed, name), "measured")
        save("execution_count", len(calls), "measured")
        save("rejected_requests", sum(call.status == "rejected" for call in observed.calls), "measured")
        memory_labels = case.relevant_memory_ids
        memory = (evaluate_retrieval([observed.memory_ids], [memory_labels], 5)
                  if observed.memory_ids is not None and memory_labels is not None else {})
        save("memory_recall_at_5", memory.get("recall_at_k"))
        save("memory_mrr", memory.get("mrr"))

        judged = None
        if self.judge and answer and case.evidence:
            try:
                judged = parse_judge_response(self.judge(build_judge_prompt(
                    case.objective, answer, case.reference, case.evidence,
                )))
            except Exception as error:
                failures.append(f"Judge unavailable ({type(error).__name__}).")
        save("judge_correctness", judged["correctness"] if judged else None, "estimate")
        save("groundedness", judged["faithfulness"] if judged else None, "estimate")
        claim = None
        if self.verify_claim and answer and case.evidence:
            try:
                claim = self.verify_claim(answer, case.evidence)
            except Exception as error:
                failures.append(f"Claim assessment unavailable ({type(error).__name__}).")
        # Unverified evidence cannot distinguish a false answer from missing context.
        hallucination = {"Supported": 0, "Contradicted": 1}.get(claim.get("status")) if claim else None
        save("hallucination_rate", hallucination, "estimate")
        if not completed:
            failures.append("The agent did not complete with an answer.")
        if missing:
            failures.append(f"Missing successful tools: {', '.join(sorted(missing))}.")
        correctness = [metrics[name].value for name in (
            "answer_correctness", "required_tool_coverage", "argument_accuracy", "trajectory_correctness",
        ) if metrics[name].value is not None]
        save("task_correctness", mean(correctness) if correctness else None)
        weights = self.scoring.weights
        available = [(metrics[name].value, weight) for name, weight in weights.items()
                     if name in metrics and metrics[name].value is not None and weight]
        score = sum(value * weight for value, weight in available) / sum(
            weight for _, weight in available
        ) if available else None
        successful = (completed and not missing and score is not None
                      and score >= self.scoring.threshold and (answer_score is None or answer_score == 1))
        return Evaluation(case_id=case.id, completed=completed, score=score,
                          successful=successful, metrics=metrics, failures=failures)


def compare_runs(reports: dict[str, Sequence[Evaluation]]) -> list[dict]:
    rows = []
    for name, runs in reports.items():
        scores = [run.score for run in runs if run.score is not None]
        rows.append({"agent": name, "runs": len(runs), "mean_score": mean(scores) if scores else None,
                     "success_rate": ratio(sum(run.successful for run in runs), len(runs)),
                     "completion_rate": ratio(sum(run.completed for run in runs), len(runs))})
    return sorted(rows, key=lambda row: (-(row["success_rate"] or 0), -(row["mean_score"] or 0), row["agent"]))
