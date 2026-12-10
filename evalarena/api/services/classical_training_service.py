# Fits supported scikit-learn classifiers and persists their real Iris measurements.

from evalarena.agents.model_work import measure_iris
from evalarena.api.services.iris_training_persistence import classification_metrics, iris_experiment
from evalarena.database.services.experiment_service import (
    BenchmarkMeasurement, ExperimentMeasurements, ExperimentPersistenceService, MetricMeasurement, TrainingMeasurement,
)
from evalarena.training.trainer import get_models


class ClassicalTrainingService:
    def __init__(self, persistence: ExperimentPersistenceService):
        self.persistence = persistence

    def train(self, model_name: str) -> dict:
        parameters = get_models()[model_name].get_params()
        specification = iris_experiment(model_name, "scikit-learn", parameters, "iris-holdout-20-seed-42")

        def train_and_measure():
            measured = measure_iris(model_name)
            metrics = classification_metrics(measured["training_accuracy"], measured["testing_accuracy"])
            metrics.extend([
                MetricMeasurement(name="latency_ms", value=measured["average_inference_latency_ms"],
                                  split="benchmark", unit="ms"),
                MetricMeasurement(name="throughput", value=measured["inference_rows_per_second"],
                                  split="benchmark", unit="rows/second"),
            ])
            benchmark = BenchmarkMeasurement(
                benchmark_type="iris_batch_inference", sample_count=measured["inference_runs"],
                average_latency_ms=measured["average_inference_latency_ms"],
                p95_latency_ms=measured["p95_inference_latency_ms"], device="cpu",
                throughput=measured["inference_rows_per_second"], throughput_unit="rows/second",
                details={"batch_size": measured["inference_batch_size"]},
            )
            return measured, ExperimentMeasurements(
                training=TrainingMeasurement(training_seconds=measured["training_seconds"], hyperparameters=parameters),
                metrics=metrics, benchmarks=[benchmark],
            )

        experiment_id, measured = self.persistence.execute(specification, train_and_measure)
        return {**measured, "experiment_id": experiment_id.hex,
                "overfitting_gap": measured["training_accuracy"] - measured["testing_accuracy"]}
