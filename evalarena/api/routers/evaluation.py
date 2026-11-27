"""HTTP endpoint for classification evaluation."""

from fastapi import APIRouter

from evalarena.api.schemas.evaluation import EvaluationRequest, EvaluationResponse
from evalarena.api.services.evaluation_service import EvaluationService


router = APIRouter(prefix="/api/v1", tags=["Evaluation"])


@router.post("/evaluate", response_model=EvaluationResponse)
def evaluate(request: EvaluationRequest) -> EvaluationResponse:
    return EvaluationService().evaluate(request)
