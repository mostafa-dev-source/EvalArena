
from evalarena.evaluation.semantic_evaluator import (
    SemanticEvaluator,
)


def main():

    print("=== EvalArena Semantic Evaluation ===")

    # Load the real embedding model.
    evaluator = SemanticEvaluator(
        device="cpu"
    )

    print("\nLoading embedding model...")

    evaluator.load()

    # Display model information.
    info = evaluator.get_model_info()

    print("\n=== Model Information ===")

    for key, value in info.items():
        print(f"{key}: {value}")

    # Create different types of answers.
    examples = [
        {
            "prediction": "Paris is the capital of France.",
            "reference": "Paris is the capital of France.",
        },
        {
            "prediction": "The automobile is quick.",
            "reference": "The car is fast.",
        },
        {
            "prediction": (
                "Fine-tuning adapts an existing AI model "
                "to a new task."
            ),
            "reference": (
                "Fine-tuning updates a pretrained model "
                "using task-specific training data."
            ),
        },
        {
            "prediction": "London is the capital of France.",
            "reference": "Paris is the capital of France.",
        },
        {
            "prediction": "Paris is not the capital of France.",
            "reference": "Paris is the capital of France.",
        },
        {
            "prediction": "Bananas are yellow fruits.",
            "reference": "Python is a programming language.",
        },
    ]

    # Evaluate all examples.
    report = evaluator.evaluate_batch(
        examples,
        semantic_weight=0.7,
    )

    # Display individual scores.
    for index, result in enumerate(
        report["results"],
        start=1,
    ):

        print(f"\n=== Example {index} ===")

        print("Prediction:", result["prediction"])
        print("Reference:", result["reference"])

        print(
            f'Cosine Similarity: '
            f'{result["cosine_similarity"]:.4f}'
        )

        print(
            f'Semantic Score: '
            f'{result["semantic_score"]:.2%}'
        )

        print(
            f'Lexical Score: '
            f'{result["lexical_score"]:.2%}'
        )

        print(
            f'Combined Score: '
            f'{result["combined_score"]:.2%}'
        )

        print("Rating:", result["rating"])

    # Display average performance.
    print("\n=== Overall Evaluation ===")

    print("Total Examples:", report["total_examples"])

    for metric, value in report["averages"].items():

        print(f"{metric}: {value:.4f}")

    print("\n=== Similarity Ratings ===")

    for rating, count in report["ratings"].items():

        print(f"{rating}: {count}")


if __name__ == "__main__":
    main()
