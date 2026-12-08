# Exposes classical and neural CPU training endpoints.

import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
)

from evalarena.api.schemas.training import (
    ClassicalTrainingRequest,
    ClassicalTrainingResponse,
    NeuralTrainingRequest,
    NeuralTrainingResponse,
)

from evalarena.api.dependencies import (
    get_neural_training_service,
    get_classical_training_service,
)

from evalarena.api.services.neural_training_service import (
    NeuralTrainingService,
)


from evalarena.api.services.classical_training_service import ClassicalTrainingService

logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/train",
    tags=["Training"],
)


@router.post(
    "/neural",
    response_model=NeuralTrainingResponse,
    status_code=201,
)
def train_neural_model(
    request: NeuralTrainingRequest,
    service: NeuralTrainingService = Depends(
        get_neural_training_service
    ),
):

    try:

        return service.train(request)

    except (RuntimeError, OSError, ValueError):

        logger.exception(
            "Neural network training failed."
        )

        raise HTTPException(
            status_code=500,
            detail="Neural network training failed.",
        )

@router.post("/classical", response_model=ClassicalTrainingResponse, status_code=201)
def train_classical_model(
    request: ClassicalTrainingRequest,
    service: ClassicalTrainingService = Depends(get_classical_training_service),
) -> dict:
    return service.train(request.model_name)
