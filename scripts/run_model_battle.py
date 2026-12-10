
from evalarena.benchmarking.model_benchmark import benchmark_all_models
from evalarena.experiments.experiment_tracker import save_experiment


def main():
    print("\n========== EvalArena Model Battle ==========\n")

    results = benchmark_all_models(
        epochs=100,
        learning_rate=0.01,
        runs=100,
    )

    print(
        f"{'Model':<25}"
        f"{'Accuracy':>12}"
        f"{'Training (s)':>16}"
        f"{'Inference (s)':>18}"
    )

    print("-" * 71)

    for result in results:
        print(
            f"{result['model']:<25}"
            f"{result['accuracy'] * 100:>11.2f}%"
            f"{result['training_time']:>16.6f}"
            f"{result['inference_time']:>18.6f}"
        )

        save_experiment(
            model_name=result["model"],
            dataset_name="Iris",
            accuracy=result["accuracy"],
            parameters={
                "benchmark": "four_model_battle",
                "epochs": 100 if result["model"] == "PyTorchNeuralNetwork" else None,
                "learning_rate": (
                    0.01 if result["model"] == "PyTorchNeuralNetwork" else None
                ),
                "inference_runs": 100,
            },
            training_time=result["training_time"],
            inference_time=result["inference_time"],
        )

    print("\nWinner by accuracy:", results[0]["model"])
    print("All experiments saved successfully!")


if __name__ == "__main__":
    main()
