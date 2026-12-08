# Provides filtered and paginated PostgreSQL experiment history.

from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, JsonValue
from sqlalchemy.orm import Session

from evalarena.api.dependencies import get_db
from evalarena.database.services.experiment_query_service import ExperimentQueryService

router = APIRouter(prefix="/api/v1", tags=["Experiments"])


class ExperimentPage(BaseModel):
    total: int
    experiments: list[dict[str, JsonValue]]


@router.get("/experiments", response_model=ExperimentPage)
def get_experiments(
    session: Annotated[Session, Depends(get_db)],
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=1000),
    status: Literal["pending", "running", "completed", "failed", "cancelled"] | None = None,
    experiment_type: Annotated[str | None, Query(max_length=50)] = None,
    model_version_id: UUID | None = None,
    dataset_version_id: UUID | None = None,
    evaluation_protocol: Annotated[str | None, Query(max_length=120)] = None,
) -> dict:
    return ExperimentQueryService(session).list_experiments(
        offset=offset, limit=limit, status=status, experiment_type=experiment_type,
        model_version_id=model_version_id, dataset_version_id=dataset_version_id,
        evaluation_protocol=evaluation_protocol,
    )
