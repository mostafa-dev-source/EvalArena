# Evaluates RAG answers and optionally persists structured measurements.
from time import perf_counter
from uuid import uuid4

from evalarena.database.services.experiment_service import (
    ExperimentMeasurements, ExperimentPersistenceService, ExperimentSpecification, MetricMeasurement,
)
from threading import Lock

from evalarena.rag.generator import OllamaGenerator

from evalarena.rag.rag_evaluator import (
    evaluate_answer,
)

from evalarena.api.schemas.rag import (
    RAGEvaluationRequest,
    RAGEvaluationResponse,
)


class RAGEvaluationService:

    def __init__(
        self,
        model_name="qwen2.5:3b",
        judge=None,
        persistence: ExperimentPersistenceService | None = None,
    ):

        self.model_name = model_name
        self.persistence = persistence

        # Allow mock judges during testing.
        self.judge = (
            judge
            if judge is not None
            else OllamaGenerator(
                model_name=model_name
            ).generate
        )

        self.lock = Lock()

    def evaluate(self, request: RAGEvaluationRequest) -> RAGEvaluationResponse:
        if not request.persist:
            return self._evaluate(request)

        def evaluate_and_measure():
            response = self._evaluate(request)
            metrics = [
                MetricMeasurement(name=name, value=getattr(response, name), split="test", unit="ratio")
                for name in ("correctness", "faithfulness", "relevance", "exact_match", "token_f1")
            ]
            metrics.append(MetricMeasurement(
                name="latency_ms", value=response.evaluation_latency_ms, split="test", unit="ms",
            ))
            return response, ExperimentMeasurements(metrics=metrics, details={"judge_model": response.judge_model})

        specification = ExperimentSpecification(
            model_name=self.model_name, model_version="unversioned-judge-" + uuid4().hex[:12],
            framework="ollama", experiment_type="rag_evaluation",
        )
        _, response = (self.persistence or ExperimentPersistenceService()).execute(specification, evaluate_and_measure)
        return response

    def _evaluate(
        self,
        request: RAGEvaluationRequest,
    ) -> RAGEvaluationResponse:

        with self.lock:

            start = perf_counter()

            # Reuse our existing evaluation engine.
            scores = evaluate_answer(
                question=request.question,
                prediction=request.prediction,
                reference=request.reference,
                context=request.context,
                judge=self.judge,
            )

            latency_ms = (
                perf_counter() - start
            ) * 1000

            return RAGEvaluationResponse(
                **scores,
                evaluation_latency_ms=latency_ms,
                judge_model=self.model_name,
            )
