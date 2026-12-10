
import pytest
from sklearn.dummy import DummyClassifier

from evalarena.evaluation.evaluator import evaluate_model


def test_evaluator_accuracy():
    # Step 1: Create training data
    X_train = [[1], [2], [3], [4]]
    y_train = [0, 0, 1, 1]

    # Step 2: Create a dummy model
    # This model always predicts 0
    model = DummyClassifier(strategy="constant", constant=0)

    # Step 3: Train the model
    model.fit(X_train, y_train)

    # Step 4: Create test data
    X_test = [[5], [6], [7], [8]]
    y_test = [0, 0, 1, 1]

    # Step 5: Evaluate the model
    accuracy = evaluate_model(model, X_test, y_test)

    # Step 6: Check expected accuracy
    assert accuracy == pytest.approx(0.5)


def test_evaluator_perfect_accuracy():
    # Model always predicts 1
    model = DummyClassifier(strategy="constant", constant=1)

    X_train = [[1], [2], [3], [4]]
    y_train = [0, 0, 1, 1]

    model.fit(X_train, y_train)

    # All test labels are 1
    X_test = [[5], [6], [7]]
    y_test = [1, 1, 1]

    accuracy = evaluate_model(model, X_test, y_test)

    assert accuracy == pytest.approx(1.0)


def test_evaluator_zero_accuracy():
    # Model always predicts 0
    model = DummyClassifier(strategy="constant", constant=0)

    X_train = [[1], [2], [3], [4]]
    y_train = [0, 0, 1, 1]

    model.fit(X_train, y_train)

    # All test labels are 1
    X_test = [[5], [6], [7]]
    y_test = [1, 1, 1]

    accuracy = evaluate_model(model, X_test, y_test)

    assert accuracy == pytest.approx(0.0)
