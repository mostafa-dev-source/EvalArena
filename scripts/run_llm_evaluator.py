
from evalarena.evaluation.llm_evaluator import (
    LLMResponseEvaluator,
)


def main():

    evaluator = LLMResponseEvaluator()

    # Create example AI responses.
    examples = [
        {
            "question": "What is the capital of France?",
            "prediction": "Paris",
            "reference": "Paris",
            "keywords": ["Paris"],
        },
        {
            "question": "What is fine-tuning?",
            "prediction": (
                "Fine-tuning adapts a pretrained model "
                "using new training data."
            ),
            "reference": (
                "Fine-tuning adapts a pretrained model "
                "to a specific task using training data."
            ),
            "keywords": [
                "pretrained model",
                "training data",
            ],
        },
        {
            "question": "What is Python?",
            "prediction": "Python is a database.",
            "reference": "Python is a programming language.",
            "keywords": [
                "programming language",
            ],
        },
        {
            "question": "What is the capital of France?",
            "prediction": "London",
            "reference": "Paris",
            "keywords": ["Paris"],
        },
    ]

    # Evaluate all responses.
    report = evaluator.evaluate_batch(examples)

    print("=== EvalArena LLM Response Evaluation ===")

    # Display individual evaluation results.
    for index, result in enumerate(report["results"]):

        print(f"\n--- Example {index + 1} ---")

        print("Question:", examples[index]["question"])

        print("Prediction:", result["prediction"])
        print("Reference:", result["reference"])

        print(f'Exact Match: {result["exact_match"]:.2%}')
        print(f'Precision: {result["precision"]:.2%}')
        print(f'Recall: {result["recall"]:.2%}')
        print(f'F1 Score: {result["f1"]:.2%}')
        print(f'ROUGE-L: {result["rouge_l"]:.2%}')

        print(
            "Matched Keywords:",
            result["matched_keywords"],
        )

        print(
            "Missing Keywords:",
            result["missing_keywords"],
        )

        print(
            f'Overall Score: {result["overall_score"]:.2%}'
        )

        print("Rating:", result["rating"])

    # Display the final evaluation report.
    print("\n=== Overall Evaluation ===")

    print(
        "Total Examples:",
        report["total_examples"],
    )

    for metric, value in report["averages"].items():

        if value is None:
            print(f"{metric}: N/A")

        else:
            print(f"{metric}: {value:.2%}")

    print("\n=== Match Ratings ===")

    for rating, count in report["ratings"].items():

        print(f"{rating}: {count}")


if __name__ == "__main__":
    main()
