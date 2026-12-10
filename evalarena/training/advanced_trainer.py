from collections.abc import Callable

import torch
import torch.nn as nn

from sklearn.model_selection import train_test_split

from evalarena.data.dataset import load_dataset
from evalarena.training.early_stopping import EarlyStopping


TrainingProgressCallback = Callable[[int, int], None]


def prepare_advanced_data(validation_size=0.25, random_state=42):
    if not 0 < validation_size < 1:
        raise ValueError("validation_size must be between 0 and 1")

    X_train, X_test, y_train, y_test = load_dataset()

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=validation_size,
        random_state=random_state,
        stratify=y_train,
    )

    return (
        torch.as_tensor(X_train, dtype=torch.float32),
        torch.as_tensor(X_val, dtype=torch.float32),
        torch.as_tensor(X_test, dtype=torch.float32),
        torch.as_tensor(y_train, dtype=torch.long),
        torch.as_tensor(y_val, dtype=torch.long),
        torch.as_tensor(y_test, dtype=torch.long),
    )


def train_advanced_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=300,
    learning_rate=0.01,
    patience=20,
    min_delta=0.0001,
    weight_decay=0.0,
    progress_callback: TrainingProgressCallback | None = None,
):
    if epochs <= 0:
        raise ValueError("epochs must be greater than zero")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative")

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    early_stopping = EarlyStopping(
        patience=patience,
        min_delta=min_delta,
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "epochs_trained": 0,
        "best_val_loss": None,
        "stopped_early": False,
    }

    for epoch in range(epochs):
        model.train()

        optimizer.zero_grad()

        train_predictions = model(X_train)
        train_loss = loss_fn(train_predictions, y_train)

        train_loss.backward()
        optimizer.step()

        model.eval()

        with torch.no_grad():
            val_predictions = model(X_val)
            val_loss = loss_fn(val_predictions, y_val)

        train_loss_value = float(train_loss.item())
        val_loss_value = float(val_loss.item())

        history["train_loss"].append(train_loss_value)
        history["val_loss"].append(val_loss_value)

        should_stop = early_stopping.step(
            val_loss_value,
            model,
        )

        if progress_callback is not None:
            progress_callback(epoch + 1, epochs)

        if should_stop:
            history["stopped_early"] = True
            break

    early_stopping.restore_best_weights(model)

    history["epochs_trained"] = len(history["train_loss"])
    history["best_val_loss"] = early_stopping.best_loss

    return history
