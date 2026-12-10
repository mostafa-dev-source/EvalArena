
from pydantic import BaseModel, ConfigDict, Field


class StrictArguments(BaseModel):
    """
    Base schema for all tool arguments.

    Reject unexpected fields, incorrect types
    and non-finite numeric values.
    """

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )


class EmptyArguments(StrictArguments):
    """Schema for tools that require no arguments."""

    pass


class OverfittingArguments(StrictArguments):

    training_accuracy: float = Field(
        ge=0,
        le=1,
        description="Model training accuracy.",
    )

    testing_accuracy: float = Field(
        ge=0,
        le=1,
        description="Model testing accuracy.",
    )


class OptimizationArguments(StrictArguments):

    latency_ms: float = Field(
        ge=0,
        description="Inference latency in milliseconds.",
    )


class CompareModelsArguments(StrictArguments):

    model_a: str = Field(
        min_length=1,
        description="Name of the first model.",
    )

    accuracy_a: float = Field(
        ge=0,
        le=1,
    )

    model_b: str = Field(
        min_length=1,
        description="Name of the second model.",
    )

    accuracy_b: float = Field(
        ge=0,
        le=1,
    )
