
import time


def benchmark_training(model, X_train, y_train):

    # TODO 1: Record the starting time
    # Hint: time.perf_counter()
    start_time = time.perf_counter()


    # TODO 2: Train the model
    # Hint: model.fit()
    model.fit(X_train, y_train)

    # TODO 3: Record the ending time
    end_time = time.perf_counter()

    # TODO 4: Calculate training duration
    training_duration = end_time - start_time

    # TODO 5: Return the training duration
    return training_duration


def benchmark_inference(model, X_test):

    # TODO 1: Record the starting time
    start_time = time.perf_counter()

    # TODO 2: Make predictions
    # Hint: model.predict(X_test)
    model.predict(X_test)

    # TODO 3: Record the ending time
    end_time = time.perf_counter()

    # TODO 4: Calculate inference duration
    inference_duration = end_time - start_time

    # TODO 5: Return the inference duration
    return inference_duration

