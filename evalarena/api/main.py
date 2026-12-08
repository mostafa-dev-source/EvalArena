# Registers EvalArena API routes and translates database failures safely.
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from evalarena.api.routers import persistence
from evalarena.database.connection import DatabaseConfigurationError
from evalarena.api.routers import llm

from evalarena.api.routers import (
    models,
    experiments,
    evaluation,
)


app = FastAPI(
    title="EvalArena API",
    description="AI Testing and Training Laboratory",
    version="0.1.0",
)



# Register all API routers.
app.include_router(models.router)
app.include_router(experiments.router)
app.include_router(evaluation.router)
app.include_router(llm.router)


@app.get("/")
def root():

    return {
        "name": "EvalArena",
        "version": "0.1.0",
        "message": "Welcome to EvalArena API",
    }


@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "service": "evalarena-api",
    }

from evalarena.api.routers import rag

app.include_router(rag.router)


from evalarena.api.routers.training import (
    router as training_router,
)

app.include_router(training_router)


# Registers the multi-agent API endpoints.

from evalarena.api.routers import agents

app.include_router(agents.router)

from evalarena.api.routers.database import (
    router as database_router,
)

app.include_router(database_router)


app.include_router(persistence.router)

logger = logging.getLogger(__name__)


@app.exception_handler(SQLAlchemyError)
@app.exception_handler(DatabaseConfigurationError)
async def database_failure(request: Request, error: Exception) -> JSONResponse:
    logger.warning("Database operation failed", extra={"error_type": type(error).__name__})
    if isinstance(error, IntegrityError):
        return JSONResponse(status_code=409, content={"detail": "Database record conflict"})
    return JSONResponse(status_code=503, content={"detail": "Database unavailable"})
