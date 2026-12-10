
from itertools import product
import math

import torch

from evalarena.models.regularized_network import RegularizedIrisNetwork
from evalarena.training.advanced_trainer import prepare_advanced_data
from evalarena.training.scheduled_trainer import train_with_scheduler


def hyperparameter_search(
    hidden_sizes=(8, 16),
    dropout_rates=(0.1, 0.2),
    learning_rates=(0.01,),
    weight_decays=(0.0, 0.001),
    epochs=100,
    patience=15,
    seed=42,
):
    # Make sure the search settings are not empty.
    if not hidden_sizes or not dropout_rates:
        raise ValueError("Search spaces cannot be empty.")

    if not learning_rates or not weight_decays:
        raise ValueError("Search spaces cannot be empty.")

    # Training must run for at least one epoch.
    if epochs < 1 or patience < 1:
        raise ValueError("epochs and patience must be positive.")

    # Create every possible combination of settings.
    combinations = list(
        product(
            hidden_sizes,
            dropout_rates,
            learning_rates,
            weight_decays,
        )
    )

    # Load training and validation data.
    # We do not use test data to choose the best model.
    X_train, X_val, _, y_train, y_val, _ = (
        prepare_advanced_data()
    )

    # Store the results of every experiment.
    results = []

    # Keep track of the best model we find.
    best_model = None
    best_config = None
    best_loss = float("inf")

    # Train one neural network for each combination.
    for trial_number, values in enumerate(combinations, start=1):

        # Get the settings for this experiment.
        hidden_size, dropout, lr, weight_decay = values

        # Use the same random seed for reproducibility.
        torch.manual_seed(seed)

        # Create a fresh neural network.
        model = RegularizedIrisNetwork(
            hidden_size=hidden_size,
            dropout_rate=dropout,
        )

        # Train the model with early stopping and a scheduler.
        history = train_with_scheduler(
            model=model,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            epochs=epochs,
            learning_rate=lr,
            patience=patience,
            weight_decay=weight_decay,
        )

        # Get the best validation loss from training.
        val_loss = float(history["best_val_loss"])

        # Reject invalid loss values.
        if not math.isfinite(val_loss):
            raise ValueError("Training produced invalid validation loss.")

        # Save the settings used for this experiment.
        config = {
            "hidden_size": hidden_size,
            "dropout_rate": dropout,
            "learning_rate": lr,
            "weight_decay": weight_decay,
        }

        # Save the experiment's result.
        results.append({
            "trial": trial_number,
            "config": config,
            "validation_loss": val_loss,
            "epochs_trained": history["epochs_trained"],
        })

        # Replace the best model if this one performs better.
        if val_loss < best_loss:
            best_loss = val_loss
            best_config = config.copy()
            best_model = model

    # Put the lowest validation loss first.
    results.sort(
        key=lambda item: item["validation_loss"]
    )

    # Return the winning model and all experiment results.
    return {
        "best_model": best_model,
        "best_config": best_config,
        "best_validation_loss": best_loss,
        "results": results,
        "total_trials": len(results),
    }
