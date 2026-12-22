# Exposes generation and local fine-tuning endpoints.
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
)

from evalarena.api.dependencies import (
    get_fine_tuning_service,
    get_llm_service,
)
from evalarena.api.schemas.llm import (
    FineTuningRequest,
    GenerationRequest,
    GenerationResponse,
    ModelCatalogResponse,
    OllamaGenerationRequest,
    OllamaGenerationResponse,
)
from evalarena.api.services.fine_tuning_service import FineTuningService
from evalarena.api.services.llm_service import (
    LLMService,
    ModelUnavailableError,
)

router = APIRouter(
    prefix="/api/v1/llm",
    tags=["Language Models"],
)


@router.get(
    "/models",
    response_model=ModelCatalogResponse,
)
def list_models(
    service: LLMService = Depends(get_llm_service),
):
    try:
        return service.list_models()
    except (ModelUnavailableError, RuntimeError, TimeoutError):
        raise HTTPException(
            status_code=503,
            detail="Language model catalog is unavailable.",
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


@router.post(
    "/ollama/generate",
    response_model=OllamaGenerationResponse,
)
def generate_ollama_text(
    request: OllamaGenerationRequest,
    service: LLMService = Depends(get_llm_service),
):
    try:
        return service.generate_ollama(request)
    except TimeoutError:
        raise HTTPException(
            status_code=504,
            detail="Ollama generation timed out.",
        )
    except RuntimeError:
        raise HTTPException(
            status_code=503,
            detail="Ollama generation is unavailable.",
        )
    except ValueError:
        raise HTTPException(
            status_code=422,
            detail="Invalid Ollama model or generation input.",
        )


@router.post("/fine-tune", status_code=201)
def fine_tune_model(
    request: FineTuningRequest,
    service: FineTuningService = Depends(get_fine_tuning_service),
) -> dict:
    try:
        return service.fine_tune(request)
    except (RuntimeError, OSError) as error:
        raise HTTPException(status_code=503, detail="Local fine-tuning is unavailable") from error
