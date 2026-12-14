# Score a fixed plan without dropping exceptions or counting abstentions as correct.
from collections import Counter
from math import ceil, sqrt
from statistics import mean, median
from time import perf_counter

LABELS = ("Supported", "Contradicted", "Unverified")


def ratio(num, den):
    return num / den if den else None


def wilson(hits, n):
    if not n:
        return None
    p = hits / n
    center = p + 1.96**2 / (2 * n)
    delta = 1.96 * sqrt((p * (1 - p) + 1.96**2 / (4 * n)) / n)
    return [(center + s * delta) / (1 + 1.96**2 / n) for s in (-1, 1)]


class Ledger:
    def __init__(self, keys):
        self.rows: dict[str, dict] = {key: {"state": "blocked", "cause": "not_run"} for key in keys}
        if len(keys) != len(self.rows):
            raise ValueError("Duplicate check")

    def check(self, key, operation, passed, *, skip=False, blocked=False):
        if self.rows[key].get("cause") != "not_run":
            raise ValueError("Repeated check")
        row = self.rows[key]
        if skip or blocked:
            row.update(
                state="skipped" if skip else "blocked", cause="disabled" if skip else "dependency"
            )
            return None
        start = perf_counter()
        row.clear()
        try:
            value = operation()
            row["value"] = value
            row["state"] = "passed" if passed(value) else "failed"
            return value
        except Exception as exc:
            row.update(state="failed", exception=type(exc).__name__)
            return None
        finally:
            row["seconds"] = perf_counter() - start

    def summary(self, keys=None):
        rows = [self.rows[k] for k in (self.rows if keys is None else keys)]
        return {
            "planned": len(rows),
            "recorded": sum(r.get("cause") != "not_run" for r in rows),
            "exceptions": sum("exception" in r for r in rows),
            **{
                state: sum(r["state"] == state for r in rows)
                for state in ("passed", "failed", "blocked", "skipped")
            },
        }


def classification(pairs):
    matrix: dict[str, Counter[str]] = {label: Counter() for label in LABELS}
    for gold, pred in pairs:
        matrix[gold][pred or "Failure"] += 1
    n = len(pairs)
    classes = {}
    for label, row in matrix.items():
        tp = row[label]
        predicted = sum(r[label] for r in matrix.values())
        actual = sum(row.values())
        classes[label] = {
            "n": actual,
            "precision": ratio(tp, predicted),
            "recall": ratio(tp, actual),
            "f1": ratio(2 * tp, predicted + actual),
        }
    correct = sum(matrix[k][k] for k in LABELS)
    covered = sum(p in LABELS for _, p in pairs)
    risky = [p for g, p in pairs if g != "Supported"]
    decisive = sum(p in LABELS or p == "Disagreement" for _, p in pairs)
    f1 = [v["f1"] for v in classes.values() if v["f1"] is not None]
    return {
        "n": n,
        "accuracy": ratio(correct, n),
        "accuracy_ci95": wilson(correct, n),
        "macro_f1": mean(f1) if f1 else None,
        "classes": classes,
        "matrix": matrix,
        "false_supported": ratio(risky.count("Supported"), len(risky)),
        "false_contradicted": ratio(
            sum(g != "Contradicted" and p == "Contradicted" for g, p in pairs),
            sum(g != "Contradicted" for g, p in pairs),
        ),
        "risk_recall": ratio(
            sum(p in ("Unverified", "Contradicted", "Disagreement") for p in risky), len(risky)
        ),
        "abstention": ratio(decisive - covered, n),
        "failure": ratio(n - decisive, n),
        "coverage": ratio(covered, n),
        "selective_accuracy": ratio(correct, covered),
    }


def latency(values):
    if not values:
        return {"n": 0}

    def percentile(q):
        return sorted(values)[ceil(q * len(values)) - 1]

    return {
        "n": len(values),
        "mean_s": mean(values),
        "median_s": median(values),
        "p95_s": percentile(0.95),
        "p99_s": percentile(0.99) if len(values) >= 100 else None,
        "first_s": values[0],
        "warm_mean_s": mean(values[1:]) if len(values) > 1 else None,
        "per_second": ratio(len(values), sum(values)),
    }
