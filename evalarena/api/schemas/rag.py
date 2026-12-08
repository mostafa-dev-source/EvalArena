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


class RAGQueryResponse(BaseModel):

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

    exact_match: float = Field(ge=0, le=1)

    token_f1: float = Field(ge=0, le=1)

    correctness: float = Field(ge=0, le=1)

    faithfulness: float = Field(ge=0, le=1)

    relevance: float = Field(ge=0, le=1)

    evaluation_latency_ms: float = Field(ge=0)

    judge_model: str
