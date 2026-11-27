# Validates historical JSON experiment records before migration.

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class LegacyExperiment(BaseModel):

    model_config = ConfigDict(
        extra="allow",
        allow_inf_nan=False,
    )

    experiment_id: UUID

    model: str = Field(
        min_length=1,
        max_length=150,
    )

    dataset: str = Field(
        min_length=1,
        max_length=150,
    )

    parameters: dict[str, Any]

    accuracy: float = Field(
        ge=0,
        le=1,
    )

    training_time: float | None = Field(
        default=None,
        ge=0,
    )

    inference_time: float | None = Field(
        default=None,
        ge=0,
    )

    timestamp: datetime

    @field_validator("model", "dataset")
    @classmethod
    def validate_name(cls, value):

        value = value.strip()

        if not value:
            raise ValueError("Name cannot be empty")

        return value

    @field_validator(
        "accuracy",
        "training_time",
        "inference_time",
        mode="before",
    )
    @classmethod
    def validate_numeric(cls, value):

        # Reject booleans and numeric strings.
        if value is not None:

            if isinstance(value, bool):
                raise ValueError("Boolean values are invalid")

            if not isinstance(value, (int, float)):
                raise ValueError("Expected a numeric value")

        return value