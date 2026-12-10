# Validates historical experiment records before database migration.

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator


class LegacyExperiment(BaseModel):
    model_config = ConfigDict(extra="allow", allow_inf_nan=False, str_strip_whitespace=True)

    experiment_id: UUID
    model: str = Field(min_length=1, max_length=150)
    dataset: str = Field(min_length=1, max_length=150)
    parameters: dict[str, Any] = Field(default_factory=dict)
    accuracy: float | None = Field(default=None, ge=0, le=1)
    training_time: float | None = Field(default=None, ge=0)
    inference_time: float | None = Field(default=None, ge=0)
    timestamp: datetime

    @field_validator("timestamp", mode="before")
    @classmethod
    def require_iso_timestamp(cls, value):
        return datetime.fromisoformat(value) if isinstance(value, str) else cls._require_datetime(value)

    @staticmethod
    def _require_datetime(value):
        if not isinstance(value, datetime):
            raise ValueError("Expected an ISO timestamp")
        return value

    @field_validator("accuracy", "training_time", "inference_time", mode="before")
    @classmethod
    def validate_numeric(cls, value):
        if value is not None and type(value) not in (int, float):
            raise ValueError("Expected a numeric measurement")
        return value
