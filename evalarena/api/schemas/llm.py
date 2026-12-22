
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class GenerationRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    prompt: str = Field(
        min_length=1,
        max_length=4000,
    )

    max_new_tokens: int = Field(
        default=50,
        ge=1,
        le=256,
    )

    strategy: Literal[
        "greedy",
        "temperature",
        "top_k",
        "top_p",
    ] = "greedy"

    temperature: float = Field(
        default=1.0,
        gt=0,
        le=2.0,
    )

    top_k: int = Field(
        default=50,
        ge=1,
        le=1000,
    )

    top_p: float = Field(
        default=0.9,
        gt=0,
        le=1,
    )

    seed: int | None = Field(
        default=None,
        ge=0,
        le=4294967295,
    )

    @field_validator("prompt")
    @classmethod
    def validate_prompt(cls, value):

        if not value.strip():
            raise ValueError("Prompt cannot be empty.")

        return value


class GenerationResponse(BaseModel):

    model_name: str

    prompt: str
    strategy: str

    full_text: str
    generated_text: str

    input_tokens: int
    generated_tokens: int
    total_tokens: int

    generation_time: float
    tokens_per_second: float


class OllamaGenerationRequest(GenerationRequest):
    model_name: str = Field(
        min_length=1,
        max_length=255,
    )


class OllamaGenerationResponse(BaseModel):
    model_name: str
    prompt: str
    strategy: str
    full_text: str
    generated_text: str
    input_tokens: int | None = Field(default=None, ge=0)
    generated_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    generation_time: float = Field(ge=0)
    tokens_per_second: float | None = Field(default=None, ge=0)


class AvailableModel(BaseModel):
    id: str
    name: str
    provider: Literal["local", "ollama"]
    parameter_size: str | None = None
    size_bytes: int | None = Field(default=None, ge=0)


class ModelCatalogResponse(BaseModel):
    models: list[AvailableModel]



class FineTuningRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    epochs: int = Field(
        default=1,
        ge=1,
        le=5,
    )

    batch_size: int = Field(
        default=2,
        ge=1,
        le=4,
    )

    learning_rate: float = Field(
        default=0.0001,
        ge=0.000001,
        le=0.001,
    )

    num_layers: int = Field(
        default=1,
        ge=1,
        le=2,
    )

    max_length: int = Field(
        default=64,
        ge=16,
        le=128,
    )

    seed: int = Field(
        default=42,
        ge=0,
        le=4294967295,
    )

