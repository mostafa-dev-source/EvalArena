
import time
import torch

from evalarena.models.neural_network import IrisNeuralNetwork
from evalarena.training.torch_trainer import (
    prepare_torch_data,
    train_neural_network,
    evaluate_neural_network,
)
from evalarena.experiments.experiment_tracker import save_experiment


def main():
    print("\n========== EvalArena PyTorch ==========")

    # Set random seed
    torch.manual_seed(42)

    # Load dataset
    X_train, X_test, y_train, y_test = prepare_torch_data()

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Create neural network
    model = IrisNeuralNetwork()

    print("\nNeural Network Architecture:")
    print(model)

    # Hyperparameters
    epochs = 100
    learning_rate = 0.01

    # Train neural network
    print("\nTraining started...")

    start_time = time.perf_counter()

    loss_history = train_neural_network(
        model,
        X_train,
        y_train,
        epochs=epochs,
        learning_rate=learning_rate,
    )

    training_time = time.perf_counter() - start_time

    print("Training completed!")

    # Evaluate accuracy
    accuracy = evaluate_neural_network(
        model,
        X_test,
        y_test,
    )

    # Benchmark inference
    model.eval()

    with torch.no_grad():
        start_time = time.perf_counter()
        model(X_test)
        inference_time = time.perf_counter() - start_time

    # Display results
    print("\n========== Results ==========")

    print(f"Initial Loss: {loss_history[0]:.4f}")
    print(f"Final Loss: {loss_history[-1]:.4f}")

    print(f"Test Accuracy: {accuracy * 100:.2f}%")
    print(f"Training Time: {training_time:.6f} seconds")
    print(f"Inference Time: {inference_time:.6f} seconds")

    # Save experiment
    experiment_path = save_experiment(
        model_name="PyTorchNeuralNetwork",
        dataset_name="Iris",
        accuracy=accuracy,
        parameters={
            "epochs": epochs,
            "learning_rate": learning_rate,
            "optimizer": "Adam",
            "loss_function": "CrossEntropyLoss",
            "hidden_neurons": 8,
        },
        training_time=training_time,
        inference_time=inference_time,
    )

    print(f"\nExperiment saved: {experiment_path}")
    print("\n========== Finished ==========")


if __name__ == "__main__":
    main()
