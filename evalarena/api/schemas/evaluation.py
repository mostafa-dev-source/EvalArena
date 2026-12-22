from typing import Annotated


from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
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


ChunkId = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)]


class RetrievalCase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    retrieved: list[ChunkId] = Field(max_length=10)
    relevant: list[ChunkId] = Field(min_length=1, max_length=100)

    @model_validator(mode="after")
    def unique_ids(self):
        if len(set(self.retrieved)) != len(self.retrieved) or len(set(self.relevant)) != len(self.relevant):
            raise ValueError("Each list must contain unique chunk IDs.")
        return self


class RetrievalEvaluationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    cases: list[RetrievalCase] = Field(min_length=1, max_length=20)
    k: int = Field(ge=1, le=10)


class RetrievalEvaluationResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    precision_at_k: float
    recall_at_k: float
    hit_rate_at_k: float
    mrr: float
    ndcg_at_k: float
    total_queries: int
    k: int


class QuantizationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    runs: int = Field(default=3, ge=1, le=5)


class InferenceTimings(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    runs: int
    average_latency_ms: float
    min_latency_ms: float
    max_latency_ms: float
    p95_latency_ms: float


class QuantizationResponse(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)
    original_size_mb: float
    quantized_size_mb: float
    compression_ratio: float
    size_reduction_percent: float
    original_perplexity: float
    quantized_perplexity: float
    perplexity_change_percent: float
    speedup: float
    quantization_time_ms: float
    original_performance: InferenceTimings
    quantized_performance: InferenceTimings
    cosine_similarity: float
    token_agreement: float
    mean_absolute_error: float
