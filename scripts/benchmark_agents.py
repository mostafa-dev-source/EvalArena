"""Benchmark EvalArena locally and export JSON, CSV, Markdown, and PNG reports."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import TypeAdapter

from evalarena.benchmarking.agent_benchmark import (
    BenchmarkSettings, Variant, benchmark_agents, detect_regressions, load_scenarios, write_agent_reports,
)


def profiles(live: bool, model: str) -> list[Variant]:
    if live:
        return [Variant(name=f"ollama-{mode}", model=model, calling=mode, security=True, recovery=True)
                for mode in ("structured", "native")]
    return [
        Variant(name="single-baseline"),
        Variant(name="team-sequential", architecture="team"),
        Variant(name="team-protected", architecture="team", engine="langgraph",
                memory=True, optimized=True, security=True, recovery=True, workers=2),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("datasets/agent_benchmark.json"))
    parser.add_argument("--experiments", type=Path, default=Path("experiments"))
    parser.add_argument("--output", type=Path, default=Path("reports/level7/benchmark"))
    parser.add_argument("--profiles", type=Path, help="JSON list of custom benchmark variants.")
    parser.add_argument("--scenario", action="append", help="Select a scenario ID. Repeat for multiple.")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--live", action="store_true", help="Compare structured and native tool calling.")
    parser.add_argument("--model", default="qwen2.5:3b")
    parser.add_argument("--baseline", type=Path, help="Previous JSON report for regression comparison.")
    parser.add_argument("--no-chart", action="store_true")
    parser.add_argument("--objective", help="Override the objective for exactly one engineering scenario.")
    args = parser.parse_args()
    rows = load_scenarios(args.dataset)
    if args.scenario:
        rows = [row for row in rows if row.case.id in args.scenario]
        if {row.case.id for row in rows} != set(args.scenario):
            parser.error("A selected scenario is missing from the dataset.")
    elif not args.profiles:
        rows = [row for row in rows if (row.kind == "tool_call") == args.live]
    if args.objective:
        if len(rows) != 1 or rows[0].kind != "engineering":
            parser.error("--objective needs one engineering scenario.")
        rows[0].case.objective = args.objective
    variants = (TypeAdapter(list[Variant]).validate_json(args.profiles.read_text(encoding="utf-8"))
                if args.profiles else profiles(args.live, args.model))
    with TemporaryDirectory(prefix="evalarena-agent-benchmark-") as temporary:
        report = benchmark_agents(rows, variants, workdir=Path(temporary), experiments=args.experiments,
                                  settings=BenchmarkSettings(repetitions=args.repetitions, seed=args.seed))
    if args.baseline:
        report["regressions"] = detect_regressions(report, json.loads(args.baseline.read_text(encoding="utf-8")))
    outputs = write_agent_reports(report, args.output, charts=not args.no_chart)
    print("\n".join(str(path) for path in outputs.values()))


if __name__ == "__main__":
    main()
