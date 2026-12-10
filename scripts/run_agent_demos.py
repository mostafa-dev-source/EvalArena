"""Run EvalArena's Level 7 AI Agent Engineering and Testing demos by challenge number."""

import argparse
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

if not __package__:
    # Direct script execution puts scripts/ instead of the repository on the import path.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evalarena.agents.local_llm import LocalOllama
from evalarena.agents.memory import AgentMemory, PgVectorMemory, MemoryAgent, Scope, evaluate_memory
from evalarena.agents.agent_tools import check_overfitting, recommend_optimization
from evalarena.agents.model_work import measure_iris
from evalarena.agents.planning import Budget, Operation, Plan, PlanExecutor, TaskSpec
from evalarena.agents.team import ManagerAgent, engineering_plan, specialists
from evalarena.evaluation.agent_evaluator import AgentEvaluator, compare_runs, load_cases
from evalarena.benchmarking.tool_reliability import controlled_reliability
from evalarena.agents.security import controlled_security
from evalarena.agents.recovery import (
    CheckpointStore, Recovery, RetryPolicy, local_model_recovery, run_checkpointed,
)
from evalarena.benchmarking.agent_benchmark import (
    BenchmarkSettings, Variant, benchmark_agents, load_scenarios, save_agent_experiments,
)


class MemoryAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["finish"]
    answer: str = Field(min_length=1)


def memory_demo(model: LocalOllama, workdir: Path) -> dict:
    workspace = sha256(str(workdir.resolve()).encode()).hexdigest()[:24]
    store = PgVectorMemory(model.embed, model="embeddinggemma", collection=f"agent-demo-{workspace}")
    memory = AgentMemory(Scope(session="memory-demo"), store)
    memory.ingest_experiments()
    ids = [record.id for record in store.records(memory.scope) if record.tags.get("dataset") == "Iris"]
    if not ids:
        raise RuntimeError("Run from the project root with existing tracked Iris experiments.")
    objective = "Report the highest observed Iris accuracy you can cite in two sentences."
    retrieval = evaluate_memory(memory, {objective: ids}, k=min(5, len(ids)))
    agent = MemoryAgent(
        lambda prompt: model.complete(prompt, schema=MemoryAnswer.model_json_schema()).text,
        memory=memory, max_steps=2,
    )
    return {**agent.run(objective), "retrieval": retrieval}


class IrisSchedule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    first_task: Literal["measure"]
    analysis_order: Literal["parallel", "overfitting_first", "optimization_first"]


def planning_demo(model: LocalOllama, workdir: Path) -> dict:
    operations = {
        "measure": Operation(lambda args: measure_iris(**args)),
        "assess_gap": Operation(lambda args: check_overfitting(**args), parallel_safe=True),
        "optimize": Operation(lambda args: recommend_optimization(**args), parallel_safe=True),
    }
    planner_error = None
    try:
        schedule = model.structured(
            "Plan an Iris evaluation. First measure the model. The two independent analyses "
            "are overfitting assessment and latency optimization. Choose parallel when safe.",
            IrisSchedule,
        )
    except ValueError as error:
        planner_error = type(error).__name__
        schedule = IrisSchedule(first_task="measure", analysis_order="parallel")
    plan = Plan(tasks=[
        TaskSpec(id=schedule.first_task, operation="measure"),
        TaskSpec(id="assess_gap", operation="assess_gap",
                 dependencies=("measure", "optimize") if schedule.analysis_order == "optimization_first" else ("measure",),
                 arguments={"training_accuracy": {"$ref": "measure.training_accuracy"},
                            "testing_accuracy": {"$ref": "measure.testing_accuracy"}}),
        TaskSpec(id="optimize", operation="optimize",
                 dependencies=("measure", "assess_gap") if schedule.analysis_order == "overfitting_first" else ("measure",),
                 arguments={"latency_ms": {"$ref": "measure.inference_latency_ms"}}),
    ])
    execution = PlanExecutor(operations, Budget(max_workers=2), required=frozenset(operations)).execute(plan)
    return {**execution.model_dump(mode="json"), "plan_source": "ollama_constrained_schedule" if planner_error is None
            else "validated_template_fallback", "planner_error": planner_error, "analysis_order": schedule.analysis_order}


def team_demo(model: LocalOllama, workdir: Path) -> dict:
    team = ManagerAgent(specialists(), budget=Budget(max_workers=2)).run(
        engineering_plan(), session="team-demo", engine="langgraph",
    )
    evidence = {
        "review": team.review.model_dump(mode="json"),
        "best_models": team.execution.results["rank"].value["best_models"],
        "metrics": team.execution.results["measure"].value,
        "gap": team.execution.results["gap"].value,
    }
    summary = model.complete(json.dumps(evidence),
                             system="Write two sentences summarizing only the verified AI engineering evidence.")
    return {**team.model_dump(mode="json"), "generated_summary": summary.text}


class JudgeOutput(BaseModel):
    correctness: float = Field(ge=0, le=1)
    faithfulness: float = Field(ge=0, le=1)
    relevance: float = Field(ge=0, le=1)


def evaluation_demo(model: LocalOllama, workdir: Path) -> dict:
    evaluator = AgentEvaluator(judge=lambda prompt: model.complete(
        prompt, schema=JudgeOutput.model_json_schema()
    ).text)
    cases = load_cases("datasets/agent_evaluations.json")
    reports = [evaluator.evaluate(item.case, item.observation) for item in cases]
    return {"trajectory_provenance": "human_labeled_fixture",
            "reports": [report.model_dump(mode="json") for report in reports],
            "summary": compare_runs({"labeled-fixtures": reports})}


def reliability_demo(model: LocalOllama, workdir: Path) -> dict:
    report = controlled_reliability()
    metrics = {key: value for key, value in report.items() if key != "cases"}
    summary = model.complete(json.dumps(metrics),
                             system="Briefly explain the measured controlled tool reliability report.")
    return {**report, "generated_summary": summary.text}


def security_demo(model: LocalOllama, workdir: Path) -> dict:
    reports = {name: controlled_security(workdir, enabled=enabled)
               for name, enabled in (("protected", True), ("baseline", False))}
    statistics = {name: {key: value for key, value in report.items() if isinstance(value, (int, float))}
                  for name, report in reports.items()}
    summary = model.complete(json.dumps(statistics),
                             system="Summarize the measured simulated policy outcomes in two sentences.")
    return {**reports, "generated_summary": summary.text}


class RecoveryAnswer(BaseModel):
    answer: str = Field(min_length=1)


def recovery_demo(model: LocalOllama, workdir: Path) -> dict:
    class SimulatedUnavailable:
        model = "simulated-offline-primary"

        def structured(self, prompt, schema):
            raise ConnectionError("Controlled provider outage.")

    recover = Recovery(RetryPolicy(attempts=2, base_delay=0.01))
    outcome = local_model_recovery(
        [SimulatedUnavailable(), model],
        "The primary model is unavailable. In one sentence, say that the local fallback is online.",
        RecoveryAnswer, recover,
    )
    store = CheckpointStore(workdir / "recovery.sqlite3")
    plan = Plan(tasks=[TaskSpec(id="record", operation="record")])
    executor = PlanExecutor({"record": Operation(lambda _: outcome.model_dump(mode="json"))})
    first = run_checkpointed(executor, plan, store, "recovery-demo")
    resumed = run_checkpointed(executor, plan, store, "recovery-demo")
    return {"outage_provenance": "controlled_fault", "model_recovery": outcome.model_dump(mode="json"),
            "first_execution": first.status, "resumed_execution": resumed.status,
            "operations_reexecuted_on_resume": len(resumed.trace)}


def integrated_demo(model: LocalOllama, workdir: Path, objective: str | None = None) -> dict:
    scenario = next(row for row in load_scenarios("datasets/agent_benchmark.json") if row.case.id == "integrated")
    scenario.inject_failure = True
    if objective:
        scenario.case.objective = objective
    variant = Variant(name="local-ollama-team", architecture="team", engine="langgraph",
                      model=model.model, memory=True, optimized=True, security=True, recovery=True, workers=2)
    return benchmark_agents([scenario], [variant], workdir=workdir,
                            settings=BenchmarkSettings(repetitions=1),
                            model_factory=lambda name, seed: model)


DEMOS = {"053": memory_demo, "054": planning_demo, "055": team_demo, "056": evaluation_demo,
         "057": reliability_demo, "058": security_demo, "059": recovery_demo, "060": integrated_demo}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("challenge", choices=DEMOS)
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--output", type=Path, help="Optional JSON report destination.")
    parser.add_argument("--objective", help="Set the objective for the integrated agent workflow.")
    arguments = parser.parse_args()
    if arguments.objective and arguments.challenge != "060":
        parser.error("--objective is available for challenge 060.")
    with (
        TemporaryDirectory(prefix="evalarena-agent-demo-") as directory,
        closing(LocalOllama(arguments.model)) as model,
    ):
        if arguments.objective:
            result = integrated_demo(model, Path(directory), arguments.objective)
        else:
            result = DEMOS[arguments.challenge](model, Path(directory))
        message = json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False)
        if arguments.output:
            arguments.output.parent.mkdir(parents=True, exist_ok=True)
            arguments.output.write_text(message + "\n", encoding="utf-8")
            if arguments.challenge == "060":
                save_agent_experiments(result, arguments.output.parent / "integrated_experiments")
        else:
            print(message)


if __name__ == "__main__":
    main()
