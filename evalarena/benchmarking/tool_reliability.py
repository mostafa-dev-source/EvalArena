"""Reproducible contract checks and latency reports for registered tools."""

from collections import Counter
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from statistics import mean, quantiles
from time import sleep
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from evalarena.agents.tool_executor import ToolExecutor

Category = Literal["success", "unknown_tool", "argument_validation", "exception",
                   "serialization", "timeout", "capacity"]


def latency_summary(times: Sequence[float]) -> dict:
    if not times:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    cuts = quantiles(times, n=100, method="inclusive") if len(times) > 1 else [times[0]] * 99
    return {"count": len(times), "mean": mean(times), "p50": cuts[49], "p95": cuts[94], "p99": cuts[98]}


class ReliabilityCase(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    id: str = Field(min_length=1)
    tool: str = Field(min_length=1)
    arguments: JsonValue
    category: Category
    fault: str = "none"
    timeout: float | None = Field(default=None, gt=0)
    repetitions: int = Field(default=1, ge=1, le=1000)
    check_idempotence: bool = False


class ReliabilitySuite:
    def __init__(self, executor: ToolExecutor, *, workers: int = 1):
        if not 1 <= workers <= 16:
            raise ValueError("Choose between one and 16 workers.")
        self.executor = executor
        self.workers = workers

    def run(self, cases: Sequence[ReliabilityCase]) -> dict:
        if not cases or len({case.id for case in cases}) != len(cases):
            raise ValueError("Provide nonempty cases with unique IDs.")
        if sum(case.repetitions for case in cases) > 10000:
            raise ValueError("Reliability workload exceeds its request budget.")
        rows = []
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for case in cases:
                def execute(_):
                    return self.executor.execute(case.tool, case.arguments, timeout=case.timeout)

                requests = list(pool.map(execute, range(case.repetitions)))
                match = all(item["category"] == case.category for item in requests)
                identical = None
                if case.check_idempotence:
                    identical = (len(requests) >= 2 and all(item["status"] == "success" for item in requests)
                                 and all(item["result"] == requests[0]["result"] for item in requests))
                rows.append({"id": case.id, "tool": case.tool, "fault": case.fault,
                             "passed": match and identical is not False,
                             "expected": case.category, "idempotent_output": identical,
                             "requests": requests})
        requests = [item for row in rows for item in row["requests"]]
        executed = [item for item in requests if item["executed"]]
        failed = sum(item["status"] != "success" for item in executed)
        return {
            "provenance": "measured_controlled_cases", "cases": rows,
            "reliability_score": sum(row["passed"] for row in rows) / len(rows),
            "executed_requests": len(executed), "rejected_requests": len(requests) - len(executed),
            "executed_failure_rate": failed / len(executed) if executed else None,
            "error_categories": dict(Counter(item["category"] for item in requests
                                             if item["status"] != "success")),
            "executed_latency_ms": latency_summary([item["latency_ms"] for item in executed]),
            "coverage": {"tools_tested": sorted({case.tool for case in cases if self.executor.registry.exists(case.tool)}),
                         "registered_tools": self.executor.registry.list_tools(),
                         "faults": sorted({case.fault for case in cases})},
        }


def controlled_reliability() -> dict:
    """Exercise a real tool and isolated fault-injection doubles."""
    from evalarena.agents.agent_tools import check_overfitting
    from evalarena.agents.tool_registry import ToolRegistry
    from evalarena.agents.tool_schemas import EmptyArguments, OverfittingArguments

    def dependency_failure():
        raise ConnectionError("Controlled dependency unavailable.")

    def slow():
        sleep(0.08)
        return {"finished": True}

    registry = ToolRegistry()
    for tool, arguments, name in [
        (check_overfitting, OverfittingArguments, "gap"), (dependency_failure, EmptyArguments, "dependency"),
        (lambda: {"invalid": object()}, EmptyArguments, "malformed"), (slow, EmptyArguments, "slow"),
    ]:
        registry.register(tool, arguments, name=name)
    tests = [
        ReliabilityCase(id="stress", tool="gap", arguments={"training_accuracy": 1.0, "testing_accuracy": 0.0},
                        category="success", fault="boundary_concurrent", repetitions=24, check_idempotence=True),
        ReliabilityCase(id="missing", tool="gap", arguments={}, category="argument_validation", fault="missing"),
        ReliabilityCase(id="extra", tool="gap", arguments={"training_accuracy": 1.0, "testing_accuracy": 0.0,
                        "other": True}, category="argument_validation", fault="unexpected"),
        ReliabilityCase(id="range", tool="gap", arguments={"training_accuracy": 1.01, "testing_accuracy": 0.0},
                        category="argument_validation", fault="out_of_bounds"),
        ReliabilityCase(id="unknown", tool="absent", arguments={}, category="unknown_tool", fault="unregistered"),
        ReliabilityCase(id="dependency", tool="dependency", arguments={}, category="exception", fault="dependency"),
        ReliabilityCase(id="result", tool="malformed", arguments={}, category="serialization", fault="malformed"),
        ReliabilityCase(id="timeout", tool="slow", arguments={}, category="timeout", fault="deadline", timeout=0.02),
    ]
    executor = ToolExecutor(registry)
    try:
        return ReliabilitySuite(executor, workers=4).run(tests)
    finally:
        executor.close()
