import time
import re
from evalarena.evaluation.grounding import words
from collections import Counter

from evalarena.evaluation.grounding import CERTAINTY, HEDGE, NEGATION, REFERENCE, bounded, key, numbers


class HybridHallucinationDetector:
    VALID_STATUSES = frozenset(("Supported", "Contradicted", "Unverified"))

    def __init__(
        self,
        claim_extractor,
        nli_detector,
        llm_verifier,
        *,
        routing="full",
    ):
        if routing not in {"full", "selective", "nli", "llm","adaptive"}:
            raise ValueError("Invalid verification route")
        self.routing = routing
        self.claim_extractor = claim_extractor
        self.nli_detector = nli_detector
        self.llm_verifier = llm_verifier

    @staticmethod
    def combine_predictions(nli_status, llm_status):

        valid_statuses = {
            "Supported",
            "Contradicted",
            "Unverified",
        }

        if nli_status not in valid_statuses:
            raise ValueError("Invalid NLI status.")

        if llm_status not in valid_statuses:
            raise ValueError("Invalid LLM status.")

        # Both models agree.
        if nli_status == llm_status:
            return nli_status

        # Both models make opposing factual decisions.
        if {nli_status, llm_status} == {
            "Supported",
            "Contradicted",
        }:
            return "Disagreement"

        # At least one model is uncertain.
        return "Unverified"

    @staticmethod
    def needs_llm(claim, nli):
        return (
            nli["status"] != "Supported"
            or nli.get("conflict", False)
            or len(nli.get("passages", [])) > 1
            or (nli.get("confidence") or 0) < 0.9
            or key(nli.get("evidence", "")) != key(claim)
            or bool(numbers(claim))
            or any(p.search(claim) for p in (NEGATION, CERTAINTY, HEDGE, REFERENCE))
        )

    @classmethod
    def route_llm(cls,route:str,claim:str,nli:dict|None)->bool:
        if route in {"full","llm"}:
            return True
        if route=="nli":
            return False
        if nli is None:
            raise ValueError("Missing NLI prediction")
        if route=="selective":
            return cls.needs_llm(claim,nli)
        if route!="adaptive":
            raise ValueError("Unknown route")
        # A neutral vote cannot be promoted under the conservative merge policy.
        if nli["status"]=="Unverified" or nli.get("conflict"):
            return False
        evidence=nli.get("evidence","")
        if nli["status"]=="Supported" and key(evidence)==key(claim) and not REFERENCE.search(claim):
            return any(p["status"]!="Supported" and len(words(p["evidence"])&words(claim))>=2
                       for p in nli.get("passages",[]))
        if nli["status"]=="Contradicted" and len(nli.get("passages",[]))==1:
            def frame(text):
                return re.sub(r"\d+(?:[.,]\d+)*","#",key(text))
            if numbers(claim)!=numbers(evidence) and frame(claim)==frame(evidence):
                return False
        return True

    @classmethod
    def decision(cls, nli, llm):
        if nli and nli.get("conflict"):
            return "Unverified"
        if nli and llm:
            return cls.combine_predictions(nli["status"], llm["status"])
        status = (nli or llm)["status"]
        if status not in cls.VALID_STATUSES:
            raise ValueError("Invalid prediction")
        return status

    def verify_claim(self, claim, evidence):

        start = time.perf_counter()

        nli_result = (
            None
            if self.routing == "llm"
            else self.nli_detector.verify_claim(
                claim=claim,
                evidence=evidence,
            )
        )

        nli_latency_ms = (time.perf_counter() - start) * 1000

        start = time.perf_counter()

        use_llm = self.route_llm(self.routing,claim,nli_result)
        llm_result = (
            None
            if not use_llm
            else self.llm_verifier.verify_claim(
                claim=claim,
                evidence=evidence,
            )
        )

        llm_latency_ms = (time.perf_counter() - start) * 1000

        nli_status = nli_result["status"] if nli_result else None
        llm_status = llm_result["status"] if llm_result else None
        final_status = self.decision(nli_result, llm_result)

        return {
            "claim": claim,
            "nli_status": nli_status,
            "llm_status": llm_status,
            "final_status": final_status,
            "agreement": nli_status == llm_status if nli_status and llm_status else None,
            "nli_confidence": (nli_result or {}).get("confidence"),
            "nli_latency_ms": nli_latency_ms,
            "llm_latency_ms": llm_latency_ms,
            "nli_result": nli_result,
            "llm_result": llm_result,
        }

    def calculate_metrics(self, results):

        total = len(results)

        counts = Counter(result["final_status"] for result in results)

        supported = counts["Supported"]
        contradicted = counts["Contradicted"]
        unverified = counts["Unverified"]
        disagreements = counts["Disagreement"]

        compared = [r["agreement"] for r in results if r["agreement"] is not None]

        if total == 0:
            return {
                "total_claims": 0,
                "supported_claims": 0,
                "contradicted_claims": 0,
                "unverified_claims": 0,
                "disagreements": 0,
                "faithfulness": None,
                "risk_score": None,
                "agreement_rate": None,
                "contradiction_rate": None,
                "disagreement_rate": None,
            }

        return {
            "total_claims": total,
            "supported_claims": supported,
            "contradicted_claims": contradicted,
            "unverified_claims": unverified,
            "disagreements": disagreements,
            "faithfulness": supported / total,
            "risk_score": (contradicted + unverified + disagreements) / total,
            "agreement_rate": sum(compared) / len(compared) if compared else None,
            "contradiction_rate": contradicted / total,
            "disagreement_rate": disagreements / total,
        }

    def evaluate(self, answer, evidence):

        bounded(evidence, 16000, empty=True)
        bounded(answer, 8000, empty=True)

        total_start = time.perf_counter()

        extraction_start = time.perf_counter()

        errors: list[dict] = []
        try:
            if hasattr(self.claim_extractor, "extract_report"):
                extraction = self.claim_extractor.extract_report(answer)
                claims = [c["claim"] for c in extraction["claims"]]
            else:
                claims = self.claim_extractor.extract(answer)
                extraction = {"complete": bool(claims)}
        except (ValueError, RuntimeError, OSError, MemoryError) as exc:
            claims = []
            extraction = {"complete": False}
            errors.append({"stage": "extraction", "type": type(exc).__name__})

        extraction_latency_ms = (time.perf_counter() - extraction_start) * 1000

        results = []
        for index, claim in enumerate(claims):
            try:
                results.append(self.verify_claim(claim, evidence))
            except (ValueError, RuntimeError, OSError, MemoryError) as exc:
                errors.append({"stage": "verification", "index": index, "type": type(exc).__name__})
                results.append(
                    {
                        "claim": claim,
                        "final_status": "Failure",
                        "agreement": None,
                        "nli_latency_ms": 0,
                        "llm_latency_ms": 0,
                    }
                )
                if isinstance(exc, (MemoryError, OSError, RuntimeError)):
                    break

        metrics = self.calculate_metrics(results)
        if errors or not extraction["complete"]:
            for name in (
                "risk_score",
                "faithfulness",
                "agreement_rate",
                "disagreement_rate",
                "contradiction_rate",
            ):
                metrics[name] = None

        total_latency_ms = (time.perf_counter() - total_start) * 1000

        return {
            "answer": answer,
            "evidence": evidence,
            "results": results,
            "routing": self.routing,
            "errors": errors,
            "planned_claims": len(claims),
            "blocked_claims": len(claims) - len(results),
            "extraction": extraction,
            "state": "failed"
            if errors
            else "incomplete"
            if not extraction["complete"]
            else "scored"
            if claims
            else "no_claims",
            "uncertain": bool(
                errors
                or not extraction["complete"]
                or not claims
                or any(r["final_status"] in {"Unverified", "Disagreement"} for r in results)
            ),
            "extraction_latency_ms": extraction_latency_ms,
            "total_latency_ms": total_latency_ms,
            "total_nli_latency_ms": sum(result["nli_latency_ms"] for result in results),
            "total_llm_latency_ms": sum(result["llm_latency_ms"] for result in results),
            **metrics,
        }
