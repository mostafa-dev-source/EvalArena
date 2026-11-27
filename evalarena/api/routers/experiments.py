# Provides paginated experiment results from PostgreSQL.

import logging

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Query,
)

from sqlalchemy.orm import Session
from sqlalchemy.exc import SQLAlchemyError

from evalarena.api.dependencies import get_db

from evalarena.database.services.experiment_query_service import (
    ExperimentQueryService,
)


router = APIRouter(
    prefix="/api/v1",
    tags=["Experiments"],
)

logger = logging.getLogger(__name__)


@router.get("/experiments")
def get_experiments(
    offset: int = Query(default=0, ge=0),
    limit: int = Query(default=100, ge=1, le=1000),
    db: Session = Depends(get_db),
):

    try:

        service = ExperimentQueryService(db)

        return service.list_experiments(
            offset=offset,
            limit=limit,
        )

    except SQLAlchemyError:

        logger.error("Experiment database query failed")

        raise HTTPException(
            status_code=503,
            detail="Experiment storage unavailable",
        )