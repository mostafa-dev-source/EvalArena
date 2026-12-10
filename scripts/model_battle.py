
from evalarena.data.dataset import load_dataset
from evalarena.training.trainer import get_models
from evalarena.evaluation.evaluator import evaluate_model
from evalarena.benchmarking.benchmark import (
    benchmark_training,
    benchmark_inference
)
from evalarena.experiments.experiment_tracker import save_experiment
from evalarena.experiments.comparator import rank_models


def run_model_battle():

    # Step 1: Load the dataset
    X_train, X_test, y_train, y_test = load_dataset()

    # Step 2: Get three untrained models
    models = get_models()

    # Step 3: Create an empty results list
    results = []

    # Step 4: Loop through each model
    for name, model in models.items():

        # Step 5: Train and measure training time
        training_time = benchmark_training(
            model, X_train, y_train
        )

        # Step 6: Evaluate accuracy
        model_accuracy = evaluate_model(
            model, X_test, y_test
        )

        # Step 7: Measure inference time
        inference_time = benchmark_inference(
            model, X_test
        )

        # Step 8: Save experiment
        save_experiment(
             model_name=name,
             dataset_name="Iris",
             accuracy=float(model_accuracy),
             parameters=model.get_params(),
             training_time=training_time,
             inference_time=inference_time
)

        # Step 9: Store results
        results.append({
            "model": name,
            "accuracy": float(model_accuracy),
            "training_time": training_time,
            "inference_time": inference_time
        })

    # Step 10: Rank models by accuracy
    ranked_results = rank_models(results)

    # Step 11: Display leaderboard
    print("\n=== EvalArena Performance Leaderboard ===")

    for rank, result in enumerate(ranked_results, start=1):
        print(
            f"{rank}. {result['model']}\n"
            f"   Accuracy: {result['accuracy'] * 100:.2f}%\n"
            f"   Training Time: {result['training_time']:.6f}s\n"
            f"   Inference Time: {result['inference_time']:.6f}s\n"
        )


if __name__ == "__main__":
    run_model_battle()
