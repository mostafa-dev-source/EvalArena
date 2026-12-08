# Saves measured Iris training results using versioned datasets and explicit evaluation protocols.

from hashlib import sha256
import json

from sklearn.datasets import load_iris

from evalarena.database.services.experiment_service import ExperimentSpecification, MetricMeasurement


def iris_experiment(model_name: str, framework: str, parameters: dict, protocol: str) -> ExperimentSpecification:
    dataset = load_iris()
    checksum = sha256(dataset.data.astype("<f8").tobytes() + dataset.target.astype("<i8").tobytes()).hexdigest()
    recipe = json.dumps([model_name, framework, parameters], sort_keys=True, allow_nan=False)
    return ExperimentSpecification(
        model_name=model_name, model_version="recipe-" + sha256(recipe.encode()).hexdigest()[:24],
        framework=framework, experiment_type="classification", dataset_name="Iris",
        dataset_version="sklearn-" + checksum[:20], dataset_checksum=checksum,
        evaluation_protocol=protocol, parameters=parameters,
    )


def classification_metrics(training_accuracy: float, testing_accuracy: float,
                           validation_accuracy: float | None = None) -> list[MetricMeasurement]:
    measurements = [
        MetricMeasurement(name="accuracy", value=training_accuracy, split="train", unit="ratio"),
        MetricMeasurement(name="accuracy", value=testing_accuracy, split="test", unit="ratio"),
        MetricMeasurement(name="overfitting_gap", value=training_accuracy - testing_accuracy,
                          split="train_test", unit="ratio"),
    ]
    if validation_accuracy is not None:
        measurements.append(MetricMeasurement(name="accuracy", value=validation_accuracy,
                                              split="validation", unit="ratio"))
    return measurements
