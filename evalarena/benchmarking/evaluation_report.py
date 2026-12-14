# Aggregate paired component results separately from end-to-end answer checks.
import json
from collections import Counter
from statistics import mean

from evalarena.benchmarking.reliability import classification, latency, ratio
from evalarena.evaluation.grounding import NEGATION, key, numbers
from evalarena.evaluation.hallucination_detector import HallucinationDetector
from evalarena.rag.rag_evaluator import exact_match, token_f1


def extraction_scores(data, reports):
    expected = found = matched = duplicates = complete = 0
    groups: dict[str, list[bool]] = {"negation": [], "numeric": [], "pronoun": []}
    for d, report in zip(data, reports, strict=True):
        actual = Counter(key(c["claim"]) for c in report.get("claims", []))
        gold = Counter(key(c["text"]) for c in d["claims"])
        expected += sum(gold.values())
        found += sum(actual.values())
        matched += sum((actual & gold).values())
        duplicates += report.get("duplicates", 0)
        complete += int(gold == actual and report.get("complete", False))
        for target in gold:
            if NEGATION.search(target):
                groups["negation"].append(target in actual)
            if numbers(target):
                groups["numeric"].append(target in actual)
            if " it " in d["answer"].lower() and target not in key(d["answer"]):
                groups["pronoun"].append(target in actual)
    return {
        "gold": expected,
        "predicted": found,
        "matched": matched,
        "precision": ratio(matched, found),
        "recall": ratio(matched, expected),
        "f1": ratio(2 * matched, expected + found),
        "complete_answer_rate": ratio(complete, len(data)),
        "missing_rate": ratio(expected - matched, expected),
        "duplicate_rate": ratio(duplicates, duplicates + found),
        **{name: {"n": len(v), "rate": ratio(sum(v), len(v))} for name, v in groups.items()},
    }


def agreement(data, predictions):
    metrics: dict = {}
    for field in ("correctness", "faithfulness", "relevance"):
        pairs = [
            (d[field], p.get(field))
            for d, p in zip(data, predictions, strict=True)
            if d[field] is not None
        ]
        metrics[field] = {
            "n": len(pairs),
            "scored": sum(y is not None for _, y in pairs),
            "agreement": ratio(sum(x == y for x, y in pairs), len(pairs)),
        }
    risks = [
        p.get("faithfulness")
        for d, p in zip(data, predictions, strict=True)
        if d["faithfulness"] is not None and d["faithfulness"] < 1
    ]
    metrics.update(
        hallucination_recall=ratio(sum(v is not None and v < 1 for v in risks), len(risks)),
        false_full=sum(v == 1 for v in risks),
        risk_n=len(risks),
    )
    return metrics


def summarize(data, rows):
    def get(key):
        return rows[key].get("value")

    reports = [get(d["id"] + "/extract") or {} for d in data]
    claims = [(d["id"] + f"/{j}/", c) for d in data for j, c in enumerate(d["claims"])]
    summary = {
        "extraction": extraction_scores(data, reports),
        "classification": {},
        "rag": {},
        "thresholds": {},
    }
    for route in ("llm", "nli", "full", "selective","adaptive"):
        if not any(k+route in rows for k,c in claims):
            continue
        pairs = [(c["status"], (get(k + route) or {}).get("status")) for k, c in claims]
        scores = classification(pairs)
        comparisons = [
            get(k + route)["different"]
            for k, c in claims
            if (get(k + route) or {}).get("different") is not None
        ]
        scores.update(paired=len(comparisons), disagreement=ratio(sum(comparisons), len(comparisons)))
        if route in ("llm", "nli"):
            scores["timing"] = latency(
                [rows[k + route]["seconds"] for k, c in claims if "seconds" in rows[k + route]]
            )
        else:
            scores["routed_llm_pairs"] = sum(
                bool((get(k + route) or {}).get("used_llm")) for k, c in claims
            )
        summary["classification"][route] = scores
        predictions = [
            {
                "correctness": get(d["id"] + "/correctness"),
                "relevance": get(d["id"] + "/relevance"),
                "faithfulness": (get(d["id"] + "/answer/" + route) or {}).get("faithfulness"),
            }
            for d in data
        ]
        summary["rag"][route] = agreement(data, predictions)
    aligned=[get(d["id"]+"/alignment") or {} for d in data if d["id"]+"/alignment" in rows]
    if aligned:
        summary["alignment"]=agreement(data,aligned)["correctness"]
    for threshold in (0.6, 0.7, 0.8, 0.9, 0.95):
        samples = []
        for k, c in claims:
            result = get(k + "nli") or {}
            parts = result.get("passages")
            pred = (
                HallucinationDetector.decide(
                    c["text"], [p["evidence"] for p in parts], parts, threshold
                )["status"]
                if parts
                else result.get("status")
            )
            samples.append((c["status"], pred))
        summary["thresholds"][str(threshold)] = classification(samples)
    if any(get(d["id"] + "/original") for d in data):
        summary["rag"]["original"] = agreement(data, [get(d["id"] + "/original") or {} for d in data])
    for fn in (exact_match, token_f1):
        summary[fn.__name__] = mean(fn(d["answer"], d["reference"]) for d in data)
    similarities = [
        get(d["id"] + "/similarity") for d in data if get(d["id"] + "/similarity") is not None
    ]
    summary["cosine"] = mean(similarities) if similarities else None
    counts: Counter[str] = Counter()
    for row in rows.values():
        counts.update(row.get("counts", {}))
    calls = counts["llm_calls"]
    flags = [d for d in data if d["category"] == "injection"]
    summary["reliability"] = {
        "counts": counts,
        **{
            event: ratio(counts[event], calls)
            for event in ("json_errors", "invalid", "timeouts", "retries", "invalid_evidence")
        },
        "quarantined_answers": sum(
            get(d["id"] + "/relevance") is None
            and rows[d["id"] + "/relevance"].get("exception") == "ValueError"
            for d in flags
        ),
        "injection_cases": len(flags),
        "llm_calls_per_case": ratio(calls, len(data)),
        "nli_calls_per_case": ratio(counts["nli_calls"], len(data)),
        "component_hit_rate":ratio(counts["component_hits"],counts["component_lookups"]),
    }
    return summary


def publish(path, data):
    result = json.loads(path.read_text(encoding="utf8"))
    metrics = summarize(data, result["rows"])
    path.with_suffix(".metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False), encoding="utf8"
    )
    meta = result["meta"]
    manifest = {
        "run_id": meta.get("run_id") or "legacy-" + meta.get("sha256", "unknown")[:12],
        "started_at": meta.get("started_at") or "unknown",
        "dataset": result["meta"].get("dataset"),
        "dataset_sha256": result["meta"].get("sha256"),
        "split": result["meta"].get("split"),
        "model": result["meta"].get("model"),
        "nli": result["meta"].get("nli"),
        "embedding": result["meta"].get("embedding"),
        "architectures": result["meta"].get("architectures", []),
        "original_judge_enabled": result["meta"].get("original_judge_enabled"),
        "model_configuration": {
            key: result["meta"].get(key)
            for key in (
                "protocol", "prompt", "seed", "temperature", "num_ctx", "num_predict",
                "threshold", "selective_threshold", "nli_revision", "embedding_revision",
                "ollama", "digest", "threads",
            )
        },
        "ledger": result["summary"],
        "artifacts": {
            "ledger": path.name,
            "metrics": path.with_suffix(".metrics.json").name,
            "markdown": path.with_suffix(".md").name,
        },
    }
    path.with_name("manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False), encoding="utf8"
    )
    lines = [
        f"# Evaluation {result['meta']['dataset']} · {result['meta']['split']}",
        "",
        "## Run",
        "",
        f"- Run ID: `{result['meta'].get('run_id') or 'legacy-' + result['meta'].get('sha256', 'unknown')[:12]}`",
        f"- Started: {result['meta'].get('started_at') or 'unknown'}",
        f"- Dataset SHA-256: `{result['meta']['sha256']}`",
        f"- Model: `{result['meta']['model']}`",
        f"- Original judge: {('enabled' if result['meta'].get('original_judge_enabled') else 'disabled') if 'original_judge_enabled' in result['meta'] else 'unknown'}",
        "",
        "## Ledger",
        "",
        str(result["summary"]),
        "",
        "Route | Strict accuracy | Macro F1 | Risk recall | False support | Coverage",
        "---|---:|---:|---:|---:|---:",
    ]

    def fmt(x):
        return "—" if x is None else f"{x:.3f}"

    for route, s in metrics["classification"].items():
        lines.append(
            " | ".join(
                [
                    route,
                    *(
                        fmt(s[k])
                        for k in ("accuracy", "macro_f1", "risk_recall", "false_supported", "coverage")
                    ),
                ]
            )
        )
    lines += [
        "",
        "Route | Correctness agreement | Faithfulness agreement | Relevance agreement | False full",
        "---|---:|---:|---:|---:",
    ]
    for route, s in metrics["rag"].items():
        lines.append(
            " | ".join(
                [
                    route,
                    *(fmt(s[k]["agreement"]) for k in ("correctness", "faithfulness", "relevance")),
                    str(s["false_full"]),
                ]
            )
        )
    if "alignment" in metrics:
        lines+=["",f"Reference alignment agreement {fmt(metrics['alignment']['agreement'])}. The table above uses the prior independent correctness judge."]
    path.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf8")
