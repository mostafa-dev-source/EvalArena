
from evalarena.tuning.hyperparameter_search import hyperparameter_search


def main():
    # Start searching for the best neural network settings.
    result = hyperparameter_search()

    # Print how many models we trained.
    print("Total trials:", result["total_trials"])

    # Show the best settings we found.
    print("\nBest configuration:")
    print(result["best_config"])

    # Show the best validation loss.
    print("\nBest validation loss:")
    print(result["best_validation_loss"])

    # Display the results of every experiment.
    print("\nAll experiments:")

    for trial in result["results"]:
        print(
            f"Trial {trial['trial']}: "
            f"Loss = {trial['validation_loss']:.4f}, "
            f"Settings = {trial['config']}"
        )


if __name__ == "__main__":
    main()
