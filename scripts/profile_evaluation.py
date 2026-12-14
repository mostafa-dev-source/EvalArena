# Measure real serial calls on development inputs, without replay or cross-request caching.
import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import psutil
import torch

from evalarena.benchmarking.reliability import latency
from evalarena.evaluation.claim_extractor import ClaimExtractor
from evalarena.evaluation.grounding import PROMPT_VERSION, telemetry
from evalarena.evaluation.hallucination_detector import HallucinationDetector
from evalarena.evaluation.hybrid_detector import HybridHallucinationDetector
from evalarena.evaluation.llm_claim_verifier import LLMClaimVerifier
from evalarena.rag.generator import OllamaGenerator
from evalarena.rag.rag_evaluator import evaluate_claims, evaluate_original
from scripts.benchmark_evaluation import DATA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/profile.json"))
    parser.add_argument("--cases", type=int, choices=range(1, 27), default=6)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError("Use a new output path")
    torch.set_num_threads(2)
    process = psutil.Process()
    judge = OllamaGenerator("qwen2.5:3b", "http://127.0.0.1:11434", timeout=60).generate
    start = perf_counter()
    nli = HallucinationDetector().load()
    data = json.loads((DATA / "dev.json").read_bytes())[: args.cases]
    routes = ["original", "full", "selective"]
    rows: list[dict] = []
    output = {"prompt": PROMPT_VERSION, "nli_load_s": perf_counter() - start, "trials": rows}
    for i, d in enumerate(data):
        for route in routes[i % 3 :] + routes[: i % 3]:
            counts: Counter[str] = Counter()
            token = telemetry.set(counts)
            row = {"id": d["id"], "route": route, "counts": counts}
            inputs = (d["question"], d["answer"], d["reference"], d["evidence"], judge)
            start = perf_counter()
            process.cpu_percent()
            try:
                if route == "original":
                    counts["llm_calls"] += 1
                    result = evaluate_original(*inputs)
                else:
                    detector = HybridHallucinationDetector(
                        ClaimExtractor(judge), nli, LLMClaimVerifier(judge), routing=route
                    )
                    result = evaluate_claims(*inputs, detector)
                    report = result.pop("verification")
                    row["state"] = report["state"]
                row["scores"] = result
                row["faith_agrees"] = d["faithfulness"] == result["faithfulness"]
            except Exception as exc:
                row["error"] = type(exc).__name__
            finally:
                telemetry.reset(token)
                row["seconds"] = perf_counter() - start
                row["python_cpu_percent"] = process.cpu_percent()
                mem = process.memory_info()
                row["python_peak_bytes"] = getattr(mem, "peak_wset", mem.rss)
                rows.append(row)
                print(d["id"], route, row["seconds"], flush=True)
        output["timing"] = {
            name: latency([r["seconds"] for r in rows if r["route"] == name]) for name in routes
        }
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()
