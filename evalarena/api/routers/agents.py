# Receives API requests and returns multi-agent execution results.

import logging

from fastapi import APIRouter, Depends, HTTPException

from evalarena.agents.team import TeamResult

from evalarena.api.schemas.agents import AgentRunRequest

from evalarena.api.dependencies import get_agent_service

from evalarena.api.services.agent_service import AgentService


logger = logging.getLogger(__name__)


router = APIRouter(
    prefix="/api/v1/agents",
    tags=["AI Agents"],
)


@router.post(
    "/run",
    response_model=TeamResult,
)
def run_agents(
    request: AgentRunRequest,
    service: AgentService = Depends(get_agent_service),
):

    try:

        return service.run(request)

    except (RuntimeError, OSError, ValueError):

        logger.warning("Agent execution failed")

        raise HTTPException(
            status_code=500,
            detail="Agent execution failed.",
        )
