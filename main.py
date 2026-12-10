
from evalarena.data.dataset import load_dataset
from evalarena.training.trainer import train_model
from evalarena.evaluation.evaluator import evaluate_model
from evalarena.experiments.experiment_tracker import save_experiment


def main():
    print("=== EvalArena Experiment #001 ===")

    # Step 1: Load the Iris dataset
    X_train, X_test, y_train, y_test = load_dataset()

    # Step 2: Train the AI model
    model = train_model(X_train, y_train)

    # Step 3: Evaluate the model
    accuracy = evaluate_model(model, X_test, y_test)

    # Step 4: Save the experiment
    experiment_path = save_experiment(
        model_name="LogisticRegression",
        dataset_name="Iris",
        accuracy=float(accuracy),
        parameters=model.get_params()
    )
    

    # Step 5: Display results
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print(f"Experiment saved: {experiment_path}")
    print("Experiment completed successfully!")


if __name__ == "__main__":
    main()
