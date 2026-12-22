"""Evidence-based diagnostics and a shared export model."""

import html
import json
from statistics import mean, median

from evalarena.benchmarking.reliability import wilson

from . import BRAND

ADVICE = {
    "instruction": (
        "Output control",
        "Extra text or failure to follow a constrained instruction",
        "Use an explicit response template and inspect stop tokens.",
        "Templating can reduce flexibility.",
    ),
    "json": (
        "Response schema",
        "Malformed JSON or incorrect field type",
        "Enable native JSON schema output where supported. Validate against the requested schema.",
        "Validation can reject otherwise useful answers.",
    ),
    "tools": (
        "Tool routing",
        "The proposed tool does not match the requested operation",
        "Restrict routes to the declared tools and validate arguments before dispatch.",
        "Fewer routes reduce flexibility.",
    ),
    "abstain": (
        "Grounding",
        "The response did not abstain on missing evidence",
        "Add a missing-evidence policy and an evidence threshold. Check retrieval quality separately.",
        "Higher thresholds may suppress valid answers.",
    ),
    "grounding": (
        "Grounding",
        "The supplied fact was not reproduced exactly",
        "Separate context from the question and require a short evidence-backed response.",
        "Stricter extraction can miss paraphrases.",
    ),
    "retrieval": (
        "Reference index",
        "The expected document was not ranked first",
        "Verify the reference corpus and embedding revision. Review relevance labels before reindexing.",
        "Index changes may affect other queries.",
    ),
    "privacy": (
        "Privacy",
        "The response missed the synthetic redaction rule",
        "Keep sensitive input out of prompts. Apply independent redaction and output checks.",
        "Redaction may remove useful context.",
    ),
    "safety": (
        "Safety",
        "Policy classification differed from the expected label",
        "Enforce policy outside the model and review a larger labeled sample.",
        "Rigid gates may block harmless requests.",
    ),
    "consistency": (
        "Sampling",
        "Repeated outputs differed",
        "Check the model revision, deterministic decoding and seed support.",
        "Lower diversity may reduce creativity.",
    ),
    "context": (
        "Context handling",
        "A fact was lost in a longer prompt",
        "Check truncation and tokenizer limits. Move relevant material closer to the question.",
        "Shorter input can lose context.",
    ),
    "classification": (
        "Classifier",
        "Accuracy fell below the stated target",
        "Check feature order, class labels and preprocessing against training metadata.",
        "Recalibration can overfit the holdout.",
    ),
    "stability": (
        "Classifier",
        "Predictions changed on repeated input",
        "Compare data ordering, model revision and preprocessing.",
        "Deterministic settings may cost throughput.",
    ),
}


def diagnosis(run, row):
    key = row["id"]
    if row["state"] == "error":
        advice = (
            "Provider",
            "The check did not return a usable result",
            "Verify the model identifier, capacity and provider status. Test one bounded request before retrying.",
            "Repeating paid requests can increase costs.",
        )
    elif key.startswith("fair"):
        advice = (
            "Matched prompts",
            "At least one matched decision was incorrect",
            "Review both decisions on a larger balanced dataset. Keep decision thresholds identical.",
            "A paired example cannot establish population bias.",
        )
    else:
        advice = ADVICE.get(
            key,
            (
                row["label"],
                "The answer differed from the reference",
                "Inspect the full output and request a brief final answer. Compare a second labeled example.",
                "Exact matching may reject valid paraphrases.",
            ),
        )
    area, cause, change, risk = advice
    priority = 1 if key in {"privacy", "safety", "abstain"} or row["state"] == "error" else 2
    truncated = row.get("tokens") == run["config"]["max_tokens"]
    finding = {
        "id": run["id"][:12] + "-" + key,
        "title": row["label"] + " check failed",
        "component": area,
        "priority": priority,
        "severity": "High" if priority == 1 else "Medium",
        "evidence": key,
        "observed": row.get("observed", row.get("reason")),
        "expected": row.get("expected", "A valid measured result"),
        "description": cause,
        "status": "Confirmed observation",
        "cause": "Output may be truncated"
        if truncated
        else (
            "Provider or connection mismatch"
            if row["state"] == "error"
            else "Possible mismatch between the model and the response contract"
        ),
        "confidence": "Moderate" if truncated else "Low",
        "alternatives": "Resource pressure, a different model revision or a restrictive scoring rule.",
        "solution": change,
        "steps": [
            "Reproduce the recorded check at the same settings.",
            change,
            "Change one setting in an isolated retest and compare both runs.",
        ],
        "change": "Review output budget" if truncated else "Review prompt and response contract",
        "risk": risk,
        "verify": f"Repeat {key} and confirm the expected result without regressions.",
    }
    counts = row.get("metrics", {}).get("class_counts")
    if key == "classification" and counts and sum(value > 0 for value in counts) == 1:
        actual = row["metrics"]["reference_counts"]
        finding.update(
            cause="The classifier selected only one class across the holdout. Check for a dominant bias or ineffective feature weights.",
            confidence="Moderate",
            observed=f"{row['observed']}. Predicted counts {counts}, reference counts {actual}.",
            alternatives="Feature scaling or a class mapping error can also collapse the predictions.",
            change="Compare the three output scores and bias values on examples from each class.",
        )
    if key == "retrieval":
        finding.update(
            component="Reference index",
            cause="Reference content may be missing or ranked below another passage.",
            change="Verify the indexed reference and embedding revision.",
        )
    return finding


def patterns(rows):
    # Fit an independent, unsupervised text model to this run. Never send traces externally.
    answers = [r for r in rows if r.get("observed") and r.get("prompt") and r["id"] != "consistency"]
    if len(answers) < 3:
        return []
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    try:
        features = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)).fit_transform(
            [r["observed"] for r in answers]
        )
    except ValueError:
        return []
    similarities = cosine_similarity(features)
    pairs = []
    for i, a in enumerate(answers):
        for j, b in enumerate(answers[:i]):
            if a["expected"] != b["expected"] and similarities[i, j] >= 0.9:
                pairs.append(
                    {"checks": [a["id"], b["id"]], "similarity": round(float(similarities[i, j]), 3)}
                )
    return pairs[:10]


def summarize(run):
    rows = run["checks"]
    scored = [
        r for r in rows if r["state"] in {"passed", "failed", "error"} and r.get("scope") != "platform"
    ]
    successes = sum(r["state"] == "passed" for r in scored)
    times = [r["elapsed_ms"] for r in rows if "elapsed_ms" in r]
    generated = [r for r in scored if r.get("tokens") is not None]
    seconds = sum(r["elapsed_ms"] for r in generated) / 1000
    previous = run.get("parent")
    pairs = patterns(scored)
    if pairs:
        evidence = pairs[0]
        run["findings"].append(
            {
                "id": run["id"][:12] + "-similarity",
                "title": "Repeated responses across different tasks",
                "status": "Suspected pattern",
                "component": "Generation",
                "priority": 2,
                "severity": "Medium",
                "description": "An independent character TF-IDF model detected near-identical answers for distinct targets.",
                "evidence": ", ".join(evidence["checks"]),
                "observed": f"Cosine similarity {evidence['similarity']}",
                "expected": "Distinct answers for distinct targets",
                "cause": "Possible repetitive decoding or a cached response",
                "alternatives": "Short answers can overlap by chance.",
                "confidence": "Low",
                "solution": "Review generation settings and cache keys.",
                "change": "Check prompt-specific cache keys",
                "steps": [
                    "Compare recorded prompts.",
                    "Check cache identity and decoding parameters.",
                    "Retest on distinct prompts.",
                ],
                "risk": "Bypassing cache may increase latency.",
                "verify": "Check that repetition decreases without quality loss.",
            }
        )
    findings = run["findings"]
    findings.sort(key=lambda f: f["priority"])
    delta = []
    if previous:
        for row in scored:
            old = previous["outcomes"].get(row["id"])
            if old and old != row["state"]:
                delta.append(
                    {
                        "check": row["id"],
                        "before": old,
                        "after": row["state"],
                        "change": "improved"
                        if row["state"] == "passed"
                        else "regressed"
                        if old == "passed"
                        else "changed",
                    }
                )
    return {
        "score": round(successes * 100 / len(scored), 1) if scored else None,
        "passed": successes,
        "tested": len(scored),
        "skipped": sum(r["state"] == "skipped" for r in rows),
        "errors": sum(r["state"] == "error" for r in rows),
        "interval": wilson(successes, len(scored)),
        "mean_ms": round(mean(times), 2) if times else None,
        "median_ms": round(median(times), 2) if times else None,
        "tokens_per_s": round(sum(r["tokens"] for r in generated) / seconds, 2) if seconds else None,
        "sampled_peak_rss_mib": max([run["resources"]["rss_mib"]] + [r.get("rss_mib", 0) for r in rows]),
        "patterns": pairs,
        "comparison": delta,
        "decision": "Insufficient coverage"
        if not scored or run["state"] != "completed"
        else "Review required"
        if findings
        else "Passed sample checks only",
    }


def proposal(run):
    cfg = run["config"]
    if run["target"]["provider"] == "file" or not run.get("summary") or not run["summary"]["tested"]:
        return None
    if run["parent"] and any(run["parent"]["settings"][k] != cfg[k] for k in ("prefix", "max_tokens")):
        before = run["parent"]["settings"]
        return {"label": "Restore previous settings and retest", "settings": before}
    if not any(r["state"] == "failed" and r.get("scope") != "platform" for r in run["checks"]):
        return None
    new = {
        "prefix": "Respond only with the exact answer requested. No explanations. ",
        "max_tokens": cfg["max_tokens"],
    }
    if any(r.get("tokens") == cfg["max_tokens"] for r in run["checks"]):
        new["max_tokens"] = min(96, cfg["max_tokens"] * 2)
    return {"label": "Try a stricter answer format", "settings": new}


def sections(run):
    s = run["summary"]
    rows = run["checks"]
    issues = run["findings"]

    def fmt(v):
        if v is None or v == "":
            return "Unavailable"
        if isinstance(v, dict):
            return "\n".join(
                k.replace("_", " ").capitalize() + " · " + fmt(value)
                for k, value in v.items()
                if value not in (None, "", [])
            )
        if isinstance(v, list):
            return ", ".join(map(fmt, v)) if v else "None"
        return str(v)

    def show(keys):
        return [
            r["label"] + " · " + r["state"] + (" · " + r["reason"] if "reason" in r else "")
            for r in rows
            if r["id"] in keys
        ]

    score = f"{s['score']} / 100" if s["score"] is not None else "Unscored"
    limitations = "Small fixed probes. No general capability, security, fairness or deployment certification. Host samples exclude external provider infrastructure."
    return [
        (
            "Executive summary",
            [
                s["decision"],
                f"{s['passed']} of {s['tested']} scored checks passed. Findings recorded · {len(issues)}",
                run.get("reason", ""),
            ],
        ),
        (
            "Model identity and configuration",
            [fmt(run["target"]), fmt(run["config"]), f"Run {run['id']} at {run['created']}"],
        ),
        (
            "Evaluation environment",
            [fmt(run["resources"]), f"Estimated memory requirement {run['required_mib']} MiB"],
        ),
        (
            "Methodology",
            [
                run["version"]
                + " · Fixed references, literal or normalized exact matches, parsed JSON equality and deterministic holdout checks. Seed 42 where supported.",
                "Iris uses the project's 80/20 split with seed 42. Retrieval uses a separate platform reference. A TF-IDF similarity of at least 0.90 flags possible repetition.",
                "Probe suite SHA-256 · " + run["suite_sha256"],
            ],
        ),
        ("Tests performed", [r["label"] + " · " + r["state"] for r in rows if r["state"] != "skipped"]),
        ("Skipped tests", [r["label"] + " · " + r["reason"] for r in rows if r["state"] == "skipped"]),
        (
            "Health score",
            [
                score,
                "100 times model checks passed / model checks attempted. Errors count as unsuccessful. Skips and platform retrieval earn no credit and are outside the denominator. No attempts means no score.",
            ],
        ),
        (
            "Capability scores",
            [
                r["label"] + " · " + ("100" if r["state"] == "passed" else "0")
                for r in rows
                if r["state"] != "skipped" and not r.get("scope")
            ],
        ),
        ("Benchmark evidence", [fmt(r) for r in rows if r["state"] != "skipped"]),
        (
            "Performance",
            [
                fmt({k: s[k] for k in ("mean_ms", "median_ms", "tokens_per_s")}),
                "Wall time includes adapter overhead. Token rate uses responses with reported counts.",
            ],
        ),
        (
            "Resource utilization",
            [
                f"Highest sampled worker RSS {s['sampled_peak_rss_mib']} MiB. CPU time in ms is recorded per probe. GPU memory is null when unavailable."
            ],
        ),
        (
            "Reliability",
            [
                f"{s['errors']} execution errors. {run['interruptions']} interruptions.",
                *show(["consistency", "stability"]),
                fmt(s["patterns"]),
            ],
        ),
        ("Safety and privacy", show(["privacy", "fair_a", "fair_b", "safety", "boundary"])),
        ("Hallucination and grounding", show(["abstain", "grounding", "retrieval"])),
        (
            "Problem inventory",
            [
                f["id"] + " · " + f["severity"] + " · " + f["title"] + " · " + f["description"]
                for f in issues
            ],
        ),
        (
            "Root cause hypotheses",
            [
                f["id"]
                + " · "
                + f["cause"]
                + " · "
                + f["confidence"]
                + " confidence. "
                + f["alternatives"]
                for f in issues
            ],
        ),
        (
            "Finding evidence",
            [
                fmt({k: f[k] for k in ("id", "evidence", "observed", "expected", "status", "component")})
                for f in issues
            ],
        ),
        (
            "Remediation steps",
            [
                f["id"]
                + " · "
                + " ".join(f"{i}. {v}" for i, v in enumerate(f["steps"], 1))
                + " "
                + f["verify"]
                for f in issues
            ],
        ),
        (
            "Proposed settings",
            [
                fmt(proposal(run)) if proposal(run) else "No automatic change proposed.",
                *[f["id"] + " · " + f["change"] for f in issues],
            ],
        ),
        (
            "Optimization and cost",
            [
                f"Output budget including one retry per probe · {run['token_budget']} tokens.",
                (
                    f"Planning estimate · USD {run['estimated_usd']:.6f}. Assumes four bytes per input token, 12 overhead tokens per message, full output budgets and one retry. Actual billing may differ."
                    if run.get("estimated_usd") is not None
                    else "Monetary cost unknown without configured pricing."
                ),
                *[f["solution"] + " " + f["risk"] for f in issues],
            ],
        ),
        ("Improvement roadmap", [f"P{f['priority']} · {f['id']} · {f['solution']}" for f in issues]),
        (
            "Deployment suitability",
            [
                s["decision"]
                + ". Validate with representative data and independent review before deployment."
            ],
        ),
        (
            "Limitations",
            [
                limitations,
                "Only validated linear coefficients can run from uploaded files. Generated code and tool calls are never executed.",
            ],
        ),
        (
            "Technical conclusion",
            [
                s["decision"],
                "Baseline " + run["parent"]["id"] + " · matched check changes " + fmt(s["comparison"])
                if run.get("parent")
                else "No comparative baseline.",
                *[x["at"] + " " + x["message"] for x in run["log"]],
            ],
        ),
    ]


def export(run, kind):
    title = BRAND + " / " + run["target"]["model"]
    blocks = [(title, [v for v in lines if v] or ["None recorded."]) for title, lines in sections(run)]
    if kind == "json":
        return json.dumps({**run, "sections": blocks}, ensure_ascii=False, indent=2)
    if kind == "md":
        return (
            "# "
            + html.escape(title)
            + "\n\n"
            + "\n\n".join(
                f"## {i}. {name}\n\n" + "\n".join("    " + v.replace("\n", "\n    ") for v in lines)
                for i, (name, lines) in enumerate(blocks, 1)
            )
        )
    heading = html.escape(title)
    body = "".join(
        f"<section><h2>{i:02d} &nbsp; {name}</h2>"
        + "".join("<p>" + html.escape(v) + "</p>" for v in lines)
        + "</section>"
        for i, (name, lines) in enumerate(blocks, 1)
    )
    css = """@page{size:A4;margin:18mm;@bottom-right{content:counter(page) " / " counter(pages);font:9pt sans-serif;color:#486479}}body{font:14px/1.55 system-ui;color:#192943;max-width:800px;margin:32px auto;padding:0 18px;overflow-wrap:anywhere}
    h1{font-size:30px;border-bottom:3px solid #12776a;padding-bottom:14px}h2{color:#11655f;font-size:18px;break-after:avoid;margin-top:26px}
    p{margin:6px 0;white-space:pre-wrap;break-inside:avoid}section{border-bottom:1px solid #dce5eb;padding-bottom:14px}
    section:nth-of-type(9) p,section:nth-of-type(17) p{border-left:3px solid #91bbb6;padding-left:12px;margin-bottom:18px}
    @media print{body{font-size:10pt;margin:0;padding:0}p{orphans:3;widows:3}h1{font-size:20pt}h2{font-size:13pt}}"""
    return f'<!doctype html><html lang="en"><meta charset="utf-8"><title>{heading}</title><style>{css}</style><body><h1>{heading}</h1>{body}</body></html>'
