
from fastapi import FastAPI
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
