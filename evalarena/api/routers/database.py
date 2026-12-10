# Provides database connectivity and readiness checks.

import logging
import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from evalarena.api.dependencies import get_db


router = APIRouter(
    prefix="/api/v1/database",
    tags=["Database"],
)

logger = logging.getLogger(__name__)


@router.get("/health")
def database_health(
    db: Session = Depends(get_db),
):

    start = time.perf_counter()

    try:

        # Execute a lightweight database query.
        db.execute(text("SELECT 1")).scalar_one()

        duration_ms = (
            time.perf_counter() - start
        ) * 1000

        return {
            "status": "healthy",
            "database": "postgresql",
            "connected": True,
            "latency_ms": round(duration_ms, 3),
        }

    except SQLAlchemyError:

        logger.warning("Database health check failed")

        # Never expose credentials or internal database errors.
        raise HTTPException(
            status_code=503,
            detail="Database unavailable",
        )