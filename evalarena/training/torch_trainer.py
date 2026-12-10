
import torch
import torch.nn as nn

from evalarena.data.dataset import load_dataset


def prepare_torch_data():
    """
    Load the Iris dataset and convert it to PyTorch tensors.
    """

    X_train, X_test, y_train, y_test = load_dataset()

    X_train = torch.tensor(X_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)

    y_train = torch.tensor(y_train, dtype=torch.long)
    y_test = torch.tensor(y_test, dtype=torch.long)

    return X_train, X_test, y_train, y_test


def train_neural_network(
    model,
    X_train,
    y_train,
    epochs=100,
    learning_rate=0.01,
):
    """
    Train a PyTorch neural network and return its loss history.
    """

    loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
    )

    model.train()

    loss_history = []

    for epoch in range(epochs):

        # Clear gradients from previous iteration
        optimizer.zero_grad()

        # Forward pass
        predictions = model(X_train)

        # Calculate loss
        loss = loss_fn(predictions, y_train)

        # Backpropagation
        loss.backward()

        # Update model parameters
        optimizer.step()

        # Store training loss
        loss_history.append(loss.item())

    return loss_history


def evaluate_neural_network(model, X_test, y_test):
    """
    Evaluate the model and return test accuracy.
    """

    model.eval()

    with torch.no_grad():

        # Forward pass
        predictions = model(X_test)

        # Convert output scores into predicted classes
        predicted_labels = torch.argmax(
            predictions,
            dim=1,
        )

        # Count correct predictions
        correct_predictions = (
            predicted_labels == y_test
        ).sum().item()

        # Calculate accuracy
        accuracy = correct_predictions / len(y_test)

    return float(accuracy)
