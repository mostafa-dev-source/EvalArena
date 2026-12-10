
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class EvaluationRequest(BaseModel):
    """Validate incoming classification evaluation data."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    model_name: str = Field(
        min_length=1,
        max_length=100,
    )

    y_true: list[int] = Field(
        min_length=1,
        max_length=10000,
    )

    y_pred: list[int] = Field(
        min_length=1,
        max_length=10000,
    )

    @model_validator(mode="after")
    def validate_predictions(self):

        # Every prediction must have a corresponding
        # ground-truth label.
        if len(self.y_true) != len(self.y_pred):
            raise ValueError(
                "y_true and y_pred must have equal lengths."
            )

        return self


class EvaluationResponse(BaseModel):
    """Define the API's response contract."""

    model_name: str

    accuracy: float = Field(ge=0, le=1)

    precision: float = Field(ge=0, le=1)

    recall: float = Field(ge=0, le=1)

    f1_score: float = Field(ge=0, le=1)

    total_samples: int = Field(gt=0)

    latency_ms: float = Field(ge=0)
