"""Classification, retrieval quality and bounded optimization benchmarks."""

import subprocess

from fastapi import APIRouter, HTTPException
from evalarena.agents.model_work import benchmark_iris_cache

from evalarena.api.schemas.evaluation import (
    EvaluationRequest, EvaluationResponse, QuantizationRequest, QuantizationResponse,
    RetrievalEvaluationRequest, RetrievalEvaluationResponse,
)
from evalarena.api.services import quantization_service
from evalarena.rag.retrieval_evaluator import evaluate_retrieval
from evalarena.api.services.evaluation_service import EvaluationService


router = APIRouter(prefix="/api/v1", tags=["Evaluation"])


@router.post("/evaluate", response_model=EvaluationResponse)
def evaluate(request: EvaluationRequest) -> EvaluationResponse:
    return EvaluationService().evaluate(request)


@router.post("/evaluate/optimization")
def evaluate_optimization() -> dict:
    return benchmark_iris_cache()


@router.post("/evaluate/retrieval")
def score_retrieval(request: RetrievalEvaluationRequest) -> RetrievalEvaluationResponse:
    scores = evaluate_retrieval(
        [case.retrieved for case in request.cases],
        [case.relevant for case in request.cases],
        request.k,
    )
    return RetrievalEvaluationResponse(**scores)


@router.get("/evaluate/quantization")
def quantization_status() -> dict[str, str | None]:
    return {"unavailable_reason": quantization_service.unavailable_reason()}


@router.post("/evaluate/quantization")
def quantization(request: QuantizationRequest) -> QuantizationResponse:
    reason = quantization_service.unavailable_reason()
    if reason:
        raise HTTPException(503, reason)
    try:
        return QuantizationResponse.model_validate(quantization_service.run_quantization(request.runs))
    except BlockingIOError as exc:
        raise HTTPException(429, "Quantization is busy. Retry shortly.", headers={"Retry-After": "30"}) from exc
    except subprocess.TimeoutExpired as exc:
        raise HTTPException(504, "Quantization exceeded the two-minute limit.") from exc
    except (OSError, subprocess.SubprocessError, ValueError) as exc:
        raise HTTPException(503, "Local quantization could not complete.") from exc
