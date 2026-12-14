# Evaluates RAG answers and optionally persists structured measurements.
from functools import lru_cache
from os import getenv
from threading import Lock
from time import perf_counter
from uuid import uuid4

from evalarena.api.schemas.rag import (
    RAGEvaluationRequest,
    RAGEvaluationResponse,
)
from evalarena.database.services.experiment_service import (
    ExperimentMeasurements,
    ExperimentPersistenceService,
    ExperimentSpecification,
    MetricMeasurement,
)
from evalarena.evaluation.claim_extractor import ClaimExtractor
from evalarena.evaluation.grounding import PROMPT_VERSION, injected
from evalarena.evaluation.hybrid_detector import HybridHallucinationDetector
from evalarena.evaluation.llm_claim_verifier import LLMClaimVerifier
from evalarena.rag.generator import OllamaGenerator
from evalarena.rag.rag_evaluator import (
    evaluate_answer,
    evaluate_claims,
)


@lru_cache(maxsize=1)
def _worker_nli():
    from evalarena.evaluation.hallucination_detector import HallucinationDetector

    return HallucinationDetector().load()


class RAGEvaluationService:
    def __init__(
        self,
        model_name="qwen2.5:3b",
        judge=None,
        persistence: ExperimentPersistenceService | None = None,
        *,
        background=False,
        progress=None,
    ):

        self.model_name = model_name
        self.persistence = persistence
        self.progress = progress
        self.protocol = (
            getenv("RAG_JOB_PROTOCOL", "legacy-guarded-v1") if background else "legacy-guarded-v1"
        )
        if self.protocol not in {"legacy-guarded-v1", "full-v2", "selective-v2", "nli-v3", "adaptive-v3"}:
            raise ValueError("Unknown RAG job protocol")

        # Allow mock judges during testing.
        self.judge = judge if judge is not None else OllamaGenerator(model_name=model_name).generate

        self.lock = Lock()

    def evaluate(self, request: RAGEvaluationRequest) -> RAGEvaluationResponse:
        if not request.persist:
            return self._evaluate(request)

        def evaluate_and_measure():
            response = self._evaluate(request)
            metrics = [
                MetricMeasurement(name=name, value=getattr(response, name), split="test", unit="ratio")
                for name in ("correctness", "faithfulness", "relevance", "exact_match", "token_f1")
                if getattr(response, name) is not None
            ]
            for name in ("reference_accuracy", "completeness"):
                value = getattr(response, name)
                if value is not None:
                    metrics.append(MetricMeasurement(name=name, value=value, split="test", unit="ratio"))
            metrics.append(
                MetricMeasurement(
                    name="latency_ms",
                    value=response.evaluation_latency_ms,
                    split="test",
                    unit="ms",
                )
            )
            return response, ExperimentMeasurements(
                metrics=metrics,
                details={
                    "judge_model": response.judge_model,
                    "scoring_protocol": self.protocol,
                    "evaluation_state": response.evaluation_state,
                },
            )

        specification = ExperimentSpecification(
            model_name=self.model_name,
            model_version="unversioned-judge-" + uuid4().hex[:12],
            framework="ollama",
            experiment_type="rag_evaluation",
            parameters={
                "scoring_protocol": self.protocol,
                "prompt_version": "legacy-v1"
                if self.protocol == "legacy-guarded-v1"
                else PROMPT_VERSION,
            },
        )
        _, response = (self.persistence or ExperimentPersistenceService()).execute(
            specification, evaluate_and_measure
        )
        return response

    def _evaluate(
        self,
        request: RAGEvaluationRequest,
    ) -> RAGEvaluationResponse:

        with self.lock:
            start = perf_counter()

            if any(
                injected(value)
                for value in (request.question, request.prediction, request.reference, request.context)
            ):
                raise ValueError("Untrusted instructions quarantined")
            if self.progress:
                self.progress(0, 3)
            common = dict(
                question=request.question,
                prediction=request.prediction,
                reference=request.reference,
                context=request.context,
                judge=self.judge,
            )
            if self.protocol == "legacy-guarded-v1":
                scores = evaluate_answer(**common)
            else:
                detector = HybridHallucinationDetector(
                    ClaimExtractor(self.judge),
                    _worker_nli(),
                    LLMClaimVerifier(self.judge),
                    routing=self.protocol.split("-")[0],
                )
                scores = evaluate_claims(**common, detector=detector, progress=self.progress, aligned=self.protocol.endswith("-v3"))
                report = scores.pop("verification")
                if report["state"] == "failed":
                    raise ValueError("Claim verification failed")
                if report["state"] not in {"scored", "incomplete", "no_claims"}:
                    raise ValueError("Incomplete claim verification")
                scores.update(
                    scoring_protocol=self.protocol,
                    uncertain=report["uncertain"],
                    claim_statuses=[row["final_status"] for row in report["results"]],
                )
            if self.progress:
                self.progress(3, 3)

            latency_ms = (perf_counter() - start) * 1000

            return RAGEvaluationResponse(
                **scores,
                evaluation_latency_ms=latency_ms,
                judge_model=self.model_name,
            )
