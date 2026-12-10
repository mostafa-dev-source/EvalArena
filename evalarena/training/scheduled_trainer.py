
import torch
import torch.nn as nn

from evalarena.training.early_stopping import EarlyStopping


def train_with_scheduler(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=300,
    learning_rate=0.01,
    patience=20,
    weight_decay=0.0,
    step_size=50,
    gamma=0.5,
):
    if epochs <= 0:
        raise ValueError("epochs must be positive")

    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    if patience <= 0:
        raise ValueError("patience must be positive")

    if weight_decay < 0:
        raise ValueError("weight_decay cannot be negative")

    if step_size <= 0:
        raise ValueError("step_size must be positive")

    if not 0 < gamma <= 1:
        raise ValueError("gamma must be between 0 and 1")

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer,
        step_size=step_size,
        gamma=gamma,
    )

    early_stopping = EarlyStopping(patience=patience)

    history = {
        "train_loss": [],
        "val_loss": [],
        "learning_rates": [],
        "epochs_trained": 0,
        "best_val_loss": None,
        "stopped_early": False,
    }

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        predictions = model(X_train)
        train_loss = loss_fn(predictions, y_train)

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

        history["learning_rates"].append(
            float(optimizer.param_groups[0]["lr"])
        )

        should_stop = early_stopping.step(
            val_loss_value,
            model,
        )

        scheduler.step()

        if should_stop:
            history["stopped_early"] = True
            break

    early_stopping.restore_best_weights(model)

    history["epochs_trained"] = len(history["train_loss"])
    history["best_val_loss"] = early_stopping.best_loss

    return history
