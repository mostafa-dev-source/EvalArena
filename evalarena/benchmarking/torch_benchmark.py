
import time
import torch


def benchmark_torch_inference(model, X_test, runs=100):
    """
    Measure the average inference time of a PyTorch model.

    Args:
        model: Trained PyTorch neural network.
        X_test: Test data as a PyTorch tensor.
        runs: Number of inference runs.

    Returns:
        float: Average inference time in seconds.
    """

    if runs <= 0:
        raise ValueError("runs must be greater than 0")

    model.eval()

    inference_times = []

    with torch.no_grad():
        for _ in range(runs):
            start_time = time.perf_counter()

            model(X_test)

            end_time = time.perf_counter()

            elapsed_time = end_time - start_time
            inference_times.append(elapsed_time)

    average_time = sum(inference_times) / len(inference_times)

    return float(average_time)
