# Defines and validates the information sent to the AI agent API.

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class AgentRunRequest(BaseModel):

    model_config = ConfigDict(extra="forbid")

    session: str = Field(
        min_length=1,
        max_length=80,
    )

    dataset: Literal["Iris"] = "Iris"

    engine: Literal["python", "langgraph"] = "python"