# Validates RAG indexing, query, and evaluation payloads.
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class RAGQueryRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    top_k: int = Field(
        default=3,
        ge=1,
        le=10,
    )

    min_score: float = Field(
        default=0.3,
        ge=-1,
        le=1,
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value):

        if not value.strip():
            raise ValueError("Question cannot be empty.")

        return value


class RAGSource(BaseModel):
    reference: str
    id: str
    source: str
    score: float = Field(ge=-1, le=1)


class RankedEvidence(BaseModel):
    chunk_ids: list[str]
    retrieval_time: float = Field(ge=0)
    quarantined_count: int = Field(ge=0)
    omitted_for_budget: int = Field(ge=0)


class RAGQueryResponse(BaseModel):
    citation_status: Literal["not_applicable", "missing", "invalid", "present_unverified"] | None = None
    cited_sources: list[int] = Field(default_factory=list)
    omitted_for_budget: int = Field(default=0, ge=0)
    quarantined_count: int = Field(default=0, ge=0)
    retrieved_count: int | None = Field(default=None, ge=0)

    question: str
    answer: str

    status: Literal[
        "Generated",
        "No Evidence",
    ]

    sources: list[RAGSource]

    retrieval_time: float = Field(ge=0)
    generation_time: float = Field(ge=0)
    total_time: float = Field(ge=0)


class RAGIndexRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    chunk_size: int = Field(
        default=100,
        ge=20,
        le=500,
    )

    overlap: int = Field(
        default=20,
        ge=0,
        le=100,
    )


class RAGEvaluationRequest(BaseModel):
    persist: bool = False

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    question: str = Field(
        min_length=1,
        max_length=2000,
    )

    prediction: str = Field(
        min_length=1,
        max_length=8000,
    )

    reference: str = Field(
        min_length=1,
        max_length=8000,
    )

    context: str = Field(
        min_length=1,
        max_length=16000,
    )

    @field_validator(
        "question",
        "prediction",
        "reference",
        "context",
    )
    @classmethod
    def validate_text(cls, value):

        if not value.strip():
            raise ValueError("Text cannot be empty.")

        return value


class RAGEvaluationResponse(BaseModel):
    scoring_protocol: Literal["legacy-guarded-v1", "full-v2", "selective-v2", "nli-v3", "adaptive-v3"] = "legacy-guarded-v1"
    evaluation_state: Literal["evaluated", "unavailable", "failed"] = "evaluated"
    reference_accuracy: float | None = Field(default=None, ge=0, le=1)
    completeness: float | None = Field(default=None, ge=0, le=1)
    uncertain: bool = True
    claim_statuses: list[Literal["Supported", "Contradicted", "Unverified", "Disagreement"]] = Field(
        default_factory=list
    )

    exact_match: float = Field(ge=0, le=1)

    token_f1: float = Field(ge=0, le=1)

    correctness: float | None = Field(default=None, ge=0, le=1)

    faithfulness: float | None = Field(default=None, ge=0, le=1)

    relevance: float | None = Field(default=None, ge=0, le=1)

    evaluation_latency_ms: float = Field(ge=0)

    judge_model: str
