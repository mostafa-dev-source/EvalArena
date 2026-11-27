
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class NeuralTrainingRequest(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    model_name: Literal[
        "IrisNeuralNetwork",
        "RegularizedIrisNetwork",
    ] = "RegularizedIrisNetwork"

    dataset: Literal["Iris"] = "Iris"

    epochs: int = Field(
        default=100,
        ge=1,
        le=300,
    )

    learning_rate: float = Field(
        default=0.01,
        ge=0.00001,
        le=0.1,
    )

    patience: int = Field(
        default=20,
        ge=1,
        le=100,
    )

    weight_decay: float = Field(
        default=0.0001,
        ge=0,
        le=0.1,
    )

    hidden_size: int = Field(
        default=16,
        ge=4,
        le=128,
    )

    dropout_rate: float = Field(
        default=0.2,
        ge=0,
        le=0.8,
    )


class NeuralTrainingResponse(BaseModel):

    model_config = ConfigDict(
        allow_inf_nan=False,
    )

    experiment_id: str

    model_name: str

    dataset: str

    training_accuracy: float = Field(
        ge=0,
        le=1,
    )

    validation_accuracy: float = Field(
        ge=0,
        le=1,
    )

    testing_accuracy: float = Field(
        ge=0,
        le=1,
    )

    overfitting_gap: float = Field(
        ge=-1,
        le=1,
    )

    total_parameters: int = Field(gt=0)

    training_time: float = Field(ge=0)

    epochs_trained: int = Field(gt=0)

    stopped_early: bool

    best_val_loss: float = Field(ge=0)

    train_loss: list[float]

    val_loss: list[float]

    configuration: dict
