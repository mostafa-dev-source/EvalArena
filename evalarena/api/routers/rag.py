
from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
)
from sqlalchemy.exc import SQLAlchemyError

from evalarena.api.dependencies import (
    get_rag_service,
)

from evalarena.api.schemas.rag import (
    RAGQueryRequest,
    RAGQueryResponse,
    RAGIndexRequest,
)

from evalarena.api.services.rag_service import (
    RAGService,
    KnowledgeBaseEmptyError,
)


router = APIRouter(
    prefix="/api/v1/rag",
    tags=["RAG"],
)


@router.get("/info")
def get_rag_info(
    service: RAGService = Depends(get_rag_service),
):

    try:
        return service.get_info()

    except (RuntimeError, OSError, ValueError, SQLAlchemyError):

        raise HTTPException(
            status_code=503,
            detail="Knowledge base unavailable.",
        )


@router.post("/index")
def index_documents(
    request: RAGIndexRequest,
    service: RAGService = Depends(get_rag_service),
):

    try:
        return service.index(request)

    except ValueError:

        raise HTTPException(
            status_code=422,
            detail="Invalid indexing configuration or documents.",
        )

    except (RuntimeError, OSError, SQLAlchemyError):

        raise HTTPException(
            status_code=503,
            detail="Document indexing unavailable.",
        )


@router.post(
    "/query",
    response_model=RAGQueryResponse,
)
def query_documents(
    request: RAGQueryRequest,
    service: RAGService = Depends(get_rag_service),
):

    try:
        return service.query(request)

    except KnowledgeBaseEmptyError:

        raise HTTPException(
            status_code=409,
            detail="Index documents before querying.",
        )

    except ValueError:

        raise HTTPException(
            status_code=422,
            detail="Invalid RAG query.",
        )

    except (RuntimeError, OSError, SQLAlchemyError):

        raise HTTPException(
            status_code=503,
            detail="RAG service unavailable.",
        )




from evalarena.api.dependencies import (
    get_rag_evaluation_service,
)

from evalarena.api.schemas.rag import (
    RAGEvaluationRequest,
    RAGEvaluationResponse,
)

from evalarena.api.services.rag_evaluation_service import (
    RAGEvaluationService,
)


@router.post(
    "/evaluate",
    response_model=RAGEvaluationResponse,
)
def evaluate_rag_answer(
    request: RAGEvaluationRequest,
    service: RAGEvaluationService = Depends(
        get_rag_evaluation_service
    ),
):

    try:

        return service.evaluate(request)

    except (RuntimeError, OSError):

        raise HTTPException(
            status_code=503,
            detail="Evaluation judge unavailable.",
        )

    except ValueError:

        raise HTTPException(
            status_code=502,
            detail="Invalid evaluation result.",
        )
