# Exposes persistent job submission, lifecycle, and results over HTTP.

from collections.abc import Callable
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Header, HTTPException, Query, Response
from pydantic import ValidationError

from evalarena.api.schemas.jobs import JobPage, JobRequest, JobResponse, JobResult, JobType
from evalarena.database.models.job import Job
from evalarena.jobs.job_service import JobIdempotencyConflict, JobService
from evalarena.jobs.job_status import JobStatus

router = APIRouter(prefix="/api/v1/jobs", tags=["Jobs"])
service = JobService()


def require_job(operation: Callable[[UUID], Job], job_id: UUID) -> Job:
    try:
        return operation(job_id)
    except LookupError:
        raise HTTPException(404, "Job not found") from None


@router.post("", status_code=202, response_model=JobResponse)
def submit_job(
    payload: JobRequest,
    response: Response,
    idempotency_key: Annotated[str | None, Header(min_length=1, max_length=128)] = None,
) -> Job:
    try:
        configuration = payload.validated_configuration()
    except ValidationError as error:
        raise HTTPException(
            422,
            detail=[
                {
                    "loc": ["body", "configuration", *item["loc"]],
                    "type": item["type"],
                    "msg": item["msg"],
                }
                for item in error.errors(include_input=False, include_context=False, include_url=False)
            ],
        ) from None
    try:
        job = service.submit_job(
            payload.job_type,
            configuration,
            payload.priority,
            payload.max_retries,
            idempotency_key=idempotency_key,
            publish=False,
        )
    except JobIdempotencyConflict:
        raise HTTPException(409, "Idempotency key is already in use") from None
    response.headers["Location"] = f"/api/v1/jobs/{job.id}"
    return job


@router.get("", response_model=JobPage)
def list_jobs(
    status: JobStatus | None = None,
    job_type: JobType | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=100)] = 25,
) -> dict:
    jobs = service.list_jobs(status, job_type, offset, limit + 1)
    return {"items": jobs[:limit], "offset": offset, "limit": limit, "has_more": len(jobs) > limit}


@router.get("/{job_id}", response_model=JobResponse)
def get_job(job_id: UUID) -> Job:
    return require_job(service.get_job, job_id)


@router.get("/{job_id}/result", response_model=JobResult)
def get_result(job_id: UUID) -> dict:
    job = require_job(service.get_job, job_id)
    if job.status != JobStatus.COMPLETED or job.result is None:
        raise HTTPException(409, "Job result is unavailable")
    return {"id": job.id, "status": job.status, "result": job.result}


@router.post("/{job_id}/cancel", response_model=JobResponse)
def cancel_job(job_id: UUID) -> Job:
    return require_job(service.cancel_job, job_id)
