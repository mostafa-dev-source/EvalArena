# Run the versioned semantic regression matrix locally with independent check accounting.
import argparse
import json
import platform
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import psutil
import requests
import torch

from evalarena.benchmarking.reliability import Ledger
from evalarena.evaluation.claim_extractor import ClaimExtractor
from evalarena.evaluation.grounding import PROMPT_VERSION, key, telemetry
from evalarena.evaluation.hallucination_detector import HallucinationDetector
from evalarena.evaluation.hybrid_detector import HybridHallucinationDetector as Hybrid
from evalarena.evaluation.llm_claim_verifier import LLMClaimVerifier
from evalarena.evaluation.semantic_evaluator import SemanticEvaluator
from evalarena.evaluation.reference_alignment import reference_alignment
from evalarena.rag.generator import OllamaGenerator
from evalarena.rag.rag_evaluator import evaluate_original, independent_score

DATA = Path(__file__).resolve().parents[1] / "datasets/evaluation_v1"
ROUTES = ("nli", "llm", "full", "selective","adaptive")


def plan(data):
    keys = ["load/nli", "load/embedding"]
    diagnostic = []
    for i, d in enumerate(data):
        k = d["id"]
        keys.extend(
            f"{k}/{s}" for s in ("extract", "similarity", "original", "correctness", "relevance","alignment")
        )
        if i < 5:
            diagnostic.extend([k + "/extract", k + "/original"])
        for j in range(len(d["claims"])):
            for route in ROUTES:
                check = f"{k}/{j}/{route}"
                keys.append(check)
                if (
                    sum(x.endswith("/full") and "/answer/" not in x for x in diagnostic) < 4
                    and route in ("nli","llm","full")
                ):
                    diagnostic.append(check)
        for route in ROUTES:
            keys.append(f"{k}/answer/{route}")
        if i < 4:
            diagnostic.append(k + "/answer/full")
    return keys, diagnostic


def covers(report, claims):
    return report["complete"] and Counter(key(x["claim"]) for x in report["claims"]) == Counter(
        key(c["text"]) for c in claims
    )


def evaluate_case(d, ledger, judge, nli, embedding, live, original):
    k = d["id"]
    q, a, r, e = d["question"], d["answer"], d["reference"], d["evidence"]
    gold = d["claims"]
    stats: Counter[str] = Counter()
    token = telemetry.set(stats)

    def check(name, *args, **kwargs):
        before = stats.copy()
        result = ledger.check(k + "/" + name, *args, **kwargs)
        ledger.rows[k + "/" + name]["counts"] = dict(stats - before)
        return result

    try:
        extractor = ClaimExtractor(judge)
        verifier = LLMClaimVerifier(judge)
        report = check(
            "extract", lambda: extractor.extract_report(a), lambda x: covers(x, gold), skip=not live
        )
        check("alignment",lambda:reference_alignment(a,r,extractor,nli.verify_claim,extraction=report),
              lambda x:x["correctness"]==d["correctness"],skip=not live,blocked=not nli or report is None)
        check(
            "similarity",
            lambda: embedding.similarity(a, r),
            lambda x: -1 <= x <= 1,
            blocked=not embedding,
        )
        check(
            "original",
            lambda: evaluate_original(q, a, r, e, judge),
            lambda x: all(x[m] == d[m] for m in ("faithfulness", "correctness", "relevance")),
            skip=not live or not original,
        )
        for metric in ("correctness", "relevance"):
            check(
                metric,
                lambda: independent_score(metric, q, a, r, judge),
                lambda score: score == d[metric],
                skip=not live,
            )
        # Each distinct pair is inferred once per case. Replay decisions on those same outputs.
        cache: dict[tuple[str, str], dict | None] = {}

        def component(route, claim):
            pair = (route, claim)
            stats["component_lookups"] += 1
            if pair in cache:
                stats["component_hits"] += 1
            if pair not in cache:
                cache[pair] = None
                cache[pair] = (nli if route == "nli" else verifier).verify_claim(claim, e)
            return cache[pair]

        def resolve(route, claim):
            n = component("nli", claim) if route != "llm" else None
            if route != "llm" and n is None:
                return None
            use = Hybrid.route_llm(route,claim,n)
            llm = component("llm", claim) if use else None
            if use and llm is None:
                return None
            return {
                "status": Hybrid.decision(n, llm),
                "used_llm": use and bool(e.strip()),
                "different": n["status"] != llm["status"] if n and llm else None,
            }

        for j, c in enumerate(gold):
            for route in ROUTES:
                claim = c["text"]
                dependent = route in ("full", "selective","adaptive")
                n = cache.get(("nli", claim))
                blocked = (route != "llm" and not nli) or (
                    dependent
                    and (
                        not n
                        or (
                            Hybrid.route_llm(route,claim,n)
                            and not cache.get(("llm", claim))
                        )
                    )
                )
                check(
                    f"{j}/{route}",
                    lambda: resolve(route, claim) if dependent else component(route, claim),
                    lambda result: result["status"] == c["status"],
                    skip=not live and route != "nli",
                    blocked=blocked,
                )

        def answer(route):
            rows = [resolve(route, x["claim"]) for x in report["claims"]]
            return {
                "predictions": rows,
                "faithfulness": sum(p["status"] == "Supported" for p in rows) / len(rows)
                if rows and all(rows) and report["complete"]
                else None,
            }

        def faithful(result):
            return (
                covers(report, gold)
                and result["faithfulness"] == d["faithfulness"]
                and all(
                    p
                    and p["status"]
                    == next(c["status"] for c in gold if key(c["text"]) == key(item["claim"]))
                    for p, item in zip(result["predictions"], report["claims"], strict=True)
                )
            )

        for route in ROUTES:
            check(
                "answer/" + route,
                lambda: answer(route),
                faithful,
                skip=not live,
                blocked=report is None or (not nli and route != "llm"),
            )
    finally:
        telemetry.reset(token)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("dev", "held","validation"), default="dev")
    parser.add_argument("--out", type=Path, default=Path("outputs/evaluation"))
    parser.add_argument("--nli-only", action="store_true")
    parser.add_argument("--skip-original", action="store_true")
    parser.add_argument("--model", default="qwen2.5:3b")
    args = parser.parse_args()
    torch.set_num_threads(2)
    folder=DATA.with_name("evaluation_v2") if args.split=="validation" else DATA
    source = (folder / f"{args.split}.json").read_bytes()
    data = json.loads(source)
    keys, diagnostic = plan(data)
    ledger = Ledger(keys)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.split}.json"
    metrics_path = path.with_suffix(".metrics.json")
    markdown_path = path.with_suffix(".md")
    manifest_path = args.out / "manifest.json"
    run_log_path = args.out / "manual.log"
    for artifact in (path, metrics_path, markdown_path, manifest_path, run_log_path):
        if artifact.exists():
            raise FileExistsError("Choose a fresh --out to preserve earlier measurements")
    run_id = uuid4().hex
    started_at = datetime.now(UTC).isoformat()
    meta = {
        "run_id": run_id,
        "started_at": started_at,
        "dataset": folder.name,
        "protocol":"alignment-3",
        "split": args.split,
        "sha256": sha256(source).hexdigest(),
        "prompt": PROMPT_VERSION,
        "legacy": "567d89b",
        "python": platform.python_version(),
        "libraries": {pkg: version(pkg) for pkg in ("torch", "transformers", "sentence-transformers")},
        "platform": platform.platform(),
        "threads": 2,
        "model": args.model,
        "seed": 42,
        "temperature": 0,
        "num_ctx": 4096,
        "num_predict": 256,
        "legacy_seed": None,
        "threshold": 0.8,
        "selective_threshold": 0.9,
        "architectures": ["nli", "llm", "full", "selective", "adaptive"],
        "original_judge_enabled": not args.skip_original and not args.nli_only,
        "nli_only": args.nli_only,
        "skip_original": args.skip_original,
    }
    process = psutil.Process()
    process.cpu_percent()
    started = perf_counter()
    gen = OllamaGenerator(args.model, base_url="http://127.0.0.1:11434", timeout=60)
    if not args.nli_only:
        try:
            meta["ollama"] = requests.get(gen.base_url + "/api/version", timeout=3).json()["version"]
            meta["digest"] = next(
                m["digest"]
                for m in requests.get(gen.base_url + "/api/tags", timeout=3).json()["models"]
                if m["name"] == args.model
            )
        except (requests.RequestException, ValueError, KeyError, StopIteration):
            meta["digest"] = None
    nli = HallucinationDetector()
    emb = SemanticEvaluator(device="cpu")
    run_log_path.write_text("", encoding="utf8")
    for name, model in (("nli", nli), ("embedding", emb)):
        meta[name] = model.model_name
        ledger.check("load/" + name, lambda: model.load().is_loaded(), bool)
        if model.is_loaded():
            from huggingface_hub import try_to_load_from_cache

            file = try_to_load_from_cache(model.model_name, "config.json")
            meta[name + "_revision"] = Path(file).parent.name if isinstance(file, str) else None
    cpu_start = sum(process.cpu_times()[:2])
    for d in data:
        evaluate_case(
            d,
            ledger,
            gen.generate,
            nli if nli.is_loaded() else None,
            emb if emb.is_loaded() else None,
            not args.nli_only,
            not args.skip_original,
        )
        mem = process.memory_info()
        meta["peak_python_bytes"] = max(
            meta.get("peak_python_bytes", 0), getattr(mem, "peak_wset", mem.rss)
        )
        meta["elapsed_s"] = perf_counter() - started
        meta["python_cpu_percent"] = 100 * (sum(process.cpu_times()[:2]) - cpu_start) / meta["elapsed_s"]
        meta["last_case_cpu_percent"] = process.cpu_percent()
        result = {
            "meta": meta,
            "summary": ledger.summary(),
            "diagnostic": ledger.summary(diagnostic),
            "diagnostic_keys": diagnostic,
            "rows": ledger.rows,
        }
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
        temp.replace(path)
        case_line = f"{d['id']} {json.dumps(result['summary'], sort_keys=True)}"
        print(case_line, flush=True)
        with run_log_path.open("a", encoding="utf8") as run_log:
            run_log.write(case_line + "\n")
    from evalarena.benchmarking.evaluation_report import publish

    publish(path, data)


if __name__ == "__main__":
    main()
