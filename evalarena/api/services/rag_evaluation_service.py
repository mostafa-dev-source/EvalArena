
from time import perf_counter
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
    ):

        self.model_name = model_name

        # Allow mock judges during testing.
        self.judge = (
            judge
            if judge is not None
            else OllamaGenerator(
                model_name=model_name
            ).generate
        )

        self.lock = Lock()

    def evaluate(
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
