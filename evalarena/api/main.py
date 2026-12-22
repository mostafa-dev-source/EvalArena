# Registers API routes and translates database failures safely.
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from evalarena.api.routers import auth, jobs, monitoring, persistence, platform, verity
from evalarena.verity import BRAND
from evalarena.api.access import authorize_request
from evalarena.api.security import AuthUnavailable, settings
from evalarena.database.connection import DatabaseConfigurationError
from evalarena.telemetry import RequestSizeLimit, observe_request
from evalarena.api.routers import llm

from evalarena.api.routers import (
    models,
    experiments,
    evaluation,
)


app = FastAPI(
    title=BRAND + " API",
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
        "message": "Welcome to " + BRAND + " API",
        "display_name": BRAND,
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
app.include_router(jobs.router)
app.include_router(auth.router)
app.include_router(platform.router)
app.include_router(monitoring.router)
app.include_router(verity.router)


@app.get("/api/v1/auth/brand", include_in_schema=False)
def product_name():
    return {"name": BRAND}

app.middleware("http")(authorize_request)
app.add_middleware(RequestSizeLimit)
app.middleware("http")(observe_request)
app.add_middleware(
    CORSMiddleware, allow_origins=settings().origins, allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE"], allow_headers=["Authorization", "Content-Type", "Idempotency-Key", "X-API-Key"],
    expose_headers=["X-Request-ID", "Location"],
)

logger = logging.getLogger(__name__)


@app.exception_handler(AuthUnavailable)
async def authentication_unavailable(request: Request, error: AuthUnavailable) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": "Authentication service unavailable"})


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, error: RequestValidationError) -> JSONResponse:
    return JSONResponse(status_code=422, content={"detail": [
        {"loc": item["loc"], "type": item["type"], "msg": item["msg"]} for item in error.errors()
    ]})


@app.exception_handler(SQLAlchemyError)
@app.exception_handler(DatabaseConfigurationError)
async def database_failure(request: Request, error: Exception) -> JSONResponse:
    logger.warning("Database operation failed", extra={"error_type": type(error).__name__})
    if isinstance(error, IntegrityError):
        return JSONResponse(status_code=409, content={"detail": "Database record conflict"})
    return JSONResponse(status_code=503, content={"detail": "Database unavailable"})
