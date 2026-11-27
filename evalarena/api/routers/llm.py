
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
)

from evalarena.api.dependencies import (
    get_llm_service,
)

from evalarena.api.schemas.llm import (
    GenerationRequest,
    GenerationResponse,
)

from evalarena.api.services.llm_service import (
    LLMService,
    ModelUnavailableError,
)


router = APIRouter(
    prefix="/api/v1/llm",
    tags=["Language Models"],
)


@router.get("/info")
def get_model_info(
    service: LLMService = Depends(get_llm_service),
):

    try:
        return service.get_info()

    except ModelUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="EvalArena model is unavailable.",
        )


@router.post(
    "/generate",
    response_model=GenerationResponse,
)
def generate_text(
    request: GenerationRequest,
    service: LLMService = Depends(get_llm_service),
):

    try:
        return service.generate(request)

    except ModelUnavailableError:
        raise HTTPException(
            status_code=503,
            detail="EvalArena model is unavailable.",
        )

    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid generation input or context length.",
        )
