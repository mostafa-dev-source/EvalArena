
from evalarena.benchmarking.optimization_benchmark import (
    compare_optimized_models,
)


def main():
    # Run the complete model comparison.
    print("Starting optimization benchmark...")

    result = compare_optimized_models()

    baseline = result["baseline"]
    optimized = result["optimized"]

    # Display the original model results.
    print("\n=== BASELINE MODEL ===")

    print(f"Accuracy: {baseline['accuracy']:.2%}")
    print(f"Training time: {baseline['training_time']:.4f}s")
    print(f"Inference time: {baseline['inference_time']:.6f}s")
    print(f"Parameters: {baseline['parameters']}")

    # Display the optimized model results.
    print("\n=== OPTIMIZED MODEL ===")

    print(f"Accuracy: {optimized['accuracy']:.2%}")
    print(f"Optimization time: {optimized['optimization_time']:.4f}s")
    print(f"Inference time: {optimized['inference_time']:.6f}s")
    print(f"Parameters: {optimized['parameters']}")

    # Display the winning hyperparameters.
    print("\n=== BEST HYPERPARAMETERS ===")

    for name, value in optimized["config"].items():
        print(f"{name}: {value}")

    # Display the final comparison.
    print("\n=== FINAL RESULTS ===")

    improvement = result["accuracy_improvement"] * 100

    print(f"Accuracy change: {improvement:+.2f} percentage points")
    print(f"Total trials: {result['total_trials']}")
    print(f"Winner: {result['winner'].upper()}")


if __name__ == "__main__":
    main()
