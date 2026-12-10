
from sklearn.tree import DecisionTreeClassifier

from evalarena.benchmarking.benchmark import (
    benchmark_training,
    benchmark_inference
)


def test_benchmark_training():
    # Step 1: Create training data
    X_train = [[0, 0], [1, 1]]
    y_train = [0, 1]

    # Step 2: Create a model
    model = DecisionTreeClassifier()

    # Step 3: Train the model and measure time
    duration = benchmark_training(model, X_train, y_train)

    # Step 4: Verify the duration
    assert isinstance(duration, (int, float))
    assert duration >= 0


def test_benchmark_inference():
    # Step 1: Create training data
    X_train = [[0, 0], [1, 1]]
    y_train = [0, 1]

    # Step 2: Create and train a model
    model = DecisionTreeClassifier()
    model.fit(X_train, y_train)

    # Step 3: Create test data
    X_test = [[0.5, 0.5]]

    duration = benchmark_inference(model, X_test)

    # Step 5: Verify the duration
    assert isinstance(duration, (int, float))
    assert duration >= 0
