
import time

from collections import Counter


class HybridHallucinationDetector:

    VALID_STATUSES = {
        "Supported",
        "Contradicted",
        "Unverified",
    }

    def __init__(
        self,
        claim_extractor,
        nli_detector,
        llm_verifier,
    ):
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

    def verify_claim(self, claim, evidence):

        start = time.perf_counter()

        nli_result = self.nli_detector.verify_claim(
            claim=claim,
            evidence=evidence,
        )

        nli_latency_ms = (
            time.perf_counter() - start
        ) * 1000

        start = time.perf_counter()

        llm_result = self.llm_verifier.verify_claim(
            claim=claim,
            evidence=evidence,
        )

        llm_latency_ms = (
            time.perf_counter() - start
        ) * 1000

        nli_status = nli_result["status"]
        llm_status = llm_result["status"]

        final_status = self.combine_predictions(
            nli_status,
            llm_status,
        )

        return {
            "claim": claim,
            "nli_status": nli_status,
            "llm_status": llm_status,
            "final_status": final_status,
            "agreement": nli_status == llm_status,
            "nli_confidence": nli_result.get(
                "confidence"
            ),
            "nli_latency_ms": nli_latency_ms,
            "llm_latency_ms": llm_latency_ms,
            "nli_result": nli_result,
            "llm_result": llm_result,
        }

    def calculate_metrics(self, results):

        total = len(results)

        counts = Counter(
            result["final_status"]
            for result in results
        )

        supported = counts["Supported"]
        contradicted = counts["Contradicted"]
        unverified = counts["Unverified"]
        disagreements = counts["Disagreement"]

        agreements = sum(
            result["agreement"]
            for result in results
        )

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
            "risk_score": (
                contradicted
                + unverified
                + disagreements
            ) / total,
            "agreement_rate": agreements / total,
            "contradiction_rate": contradicted / total,
            "disagreement_rate": disagreements / total,
        }

    def evaluate(self, answer, evidence):

        if not isinstance(evidence, str):
            raise ValueError("Invalid evidence.")

        total_start = time.perf_counter()

        extraction_start = time.perf_counter()

        claims = self.claim_extractor.extract(answer)

        extraction_latency_ms = (
            time.perf_counter() - extraction_start
        ) * 1000

        results = [
            self.verify_claim(claim, evidence)
            for claim in claims
        ]

        metrics = self.calculate_metrics(results)

        total_latency_ms = (
            time.perf_counter() - total_start
        ) * 1000

        return {
            "answer": answer,
            "evidence": evidence,
            "results": results,
            "extraction_latency_ms": extraction_latency_ms,
            "total_latency_ms": total_latency_ms,
            "total_nli_latency_ms": sum(
                result["nli_latency_ms"]
                for result in results
            ),
            "total_llm_latency_ms": sum(
                result["llm_latency_ms"]
                for result in results
            ),
            **metrics,
        }
