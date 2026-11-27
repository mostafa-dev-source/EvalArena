
from pathlib import Path
from threading import Lock
from time import perf_counter

from evalarena.models.neural_network import (
    IrisNeuralNetwork,
)

from evalarena.models.regularized_network import (
    RegularizedIrisNetwork,
)

from evalarena.training.advanced_trainer import (
    prepare_advanced_data,
    train_advanced_model,
)

from evalarena.training.torch_trainer import (
    evaluate_neural_network,
)

from evalarena.experiments.experiment_tracker import (
    save_experiment,
)

from evalarena.api.schemas.training import (
    NeuralTrainingRequest,
    NeuralTrainingResponse,
)


class NeuralTrainingService:

    def __init__(
        self,
        directory="experiments",
    ):

        self.directory = directory

        self.lock = Lock()

    def create_model(
        self,
        request: NeuralTrainingRequest,
    ):

        # Reuse our original neural networks.
        if request.model_name == "IrisNeuralNetwork":

            return IrisNeuralNetwork()

        if request.model_name == "RegularizedIrisNetwork":

            return RegularizedIrisNetwork(
                hidden_size=request.hidden_size,
                dropout_rate=request.dropout_rate,
            )

        raise ValueError("Unsupported model.")

    def train(
        self,
        request: NeuralTrainingRequest,
    ) -> NeuralTrainingResponse:

        with self.lock:

            # Prepare independent dataset splits.
            (
                X_train,
                X_val,
                X_test,
                y_train,
                y_val,
                y_test,
            ) = prepare_advanced_data()

            # Create a new model for this experiment.
            model = self.create_model(request)

            # Count model parameters.
            total_parameters = sum(
                parameter.numel()
                for parameter in model.parameters()
            )

            start = perf_counter()

            # Reuse our advanced training engine.
            history = train_advanced_model(
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                epochs=request.epochs,
                learning_rate=request.learning_rate,
                patience=request.patience,
                weight_decay=request.weight_decay,
            )

            training_time = (
                perf_counter() - start
            )

            # Evaluate the restored best model.
            training_accuracy = evaluate_neural_network(
                model,
                X_train,
                y_train,
            )

            validation_accuracy = evaluate_neural_network(
                model,
                X_val,
                y_val,
            )

            testing_accuracy = evaluate_neural_network(
                model,
                X_test,
                y_test,
            )

            overfitting_gap = (
                training_accuracy
                - testing_accuracy
            )

            configuration = request.model_dump()

            # These settings only apply to the
            # regularized architecture.
            if request.model_name == "IrisNeuralNetwork":

                configuration.pop("hidden_size")
                configuration.pop("dropout_rate")

            # Validate metrics before saving.
            response = NeuralTrainingResponse(
                experiment_id="pending",
                model_name=request.model_name,
                dataset=request.dataset,
                training_accuracy=training_accuracy,
                validation_accuracy=validation_accuracy,
                testing_accuracy=testing_accuracy,
                overfitting_gap=overfitting_gap,
                total_parameters=total_parameters,
                training_time=training_time,
                epochs_trained=history["epochs_trained"],
                stopped_early=history["stopped_early"],
                best_val_loss=history["best_val_loss"],
                train_loss=history["train_loss"],
                val_loss=history["val_loss"],
                configuration=configuration,
            )

            # Reuse our existing experiment tracker.
            experiment_path = save_experiment(
                model_name=request.model_name,
                dataset_name=request.dataset,
                accuracy=testing_accuracy,
                parameters=configuration,
                training_time=training_time,
                directory=self.directory,
            )

            response.experiment_id = (
                Path(experiment_path).stem
            )

            return response
