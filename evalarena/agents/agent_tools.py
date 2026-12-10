
def get_model_metrics():
    return {
        "model": "RandomForest",
        "training_accuracy": 0.98,
        "testing_accuracy": 0.82,
        "inference_latency_ms": 120,
        "model_size_mb": 85,
    }


def check_overfitting(
    training_accuracy,
    testing_accuracy,
):
    for accuracy in (
        training_accuracy,
        testing_accuracy,
    ):
        if not 0 <= accuracy <= 1:
            raise ValueError("Invalid accuracy.")

    gap = training_accuracy - testing_accuracy

    return {
        "accuracy_gap": round(gap, 4),
        "overfitting": gap > 0.10,
        "status": (
            "Possible Overfitting"
            if gap > 0.10
            else "No Significant Gap"
        ),
    }


def recommend_optimization(latency_ms):

    if latency_ms < 0:
        raise ValueError("Invalid latency.")

    if latency_ms > 100:
        return {
            "recommendation": (
                "Benchmark quantization, "
                "batching and caching."
            ),
            "priority": "High",
        }

    return {
        "recommendation": (
            "Continue monitoring performance."
        ),
        "priority": "Low",
    }


def compare_models(
    model_a,
    accuracy_a,
    model_b,
    accuracy_b,
):
    """
    Compare two models using their accuracy
    and identify the better-performing model.
    """

    if not (
        0 <= accuracy_a <= 1
        and 0 <= accuracy_b <= 1
    ):
        raise ValueError("Invalid accuracy.")

    if accuracy_a > accuracy_b:

        winner = model_a

    elif accuracy_b > accuracy_a:

        winner = model_b

    else:

        winner = "Tie"

    return {
        "model_a": model_a,
        "accuracy_a": accuracy_a,
        "model_b": model_b,
        "accuracy_b": accuracy_b,
        "winner": winner,
        "accuracy_difference": round(
            abs(accuracy_a - accuracy_b),
            4,
        ),
    }
