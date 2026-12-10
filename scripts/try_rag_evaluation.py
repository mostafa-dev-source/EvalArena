
import json

from evalarena.rag.rag_evaluator import (
    evaluate_rag_pipeline,
)


dataset = [
    {
        "question": "What is the capital of France?",
        "reference": "Paris",
        "relevant_ids": ["doc_1"],
    },
    {
        "question": "Who created Python?",
        "reference": "Guido van Rossum",
        "relevant_ids": ["doc_2"],
    },
    {
        "question": "What is overfitting?",
        "reference": "Poor generalization to unseen data",
        "relevant_ids": ["doc_3"],
    },
]


def mock_pipeline(question):
    responses = {
        "What is the capital of France?": {
            "answer": "Paris",
            "context": "Paris is the capital of France.",
            "retrieved_ids": ["doc_1"],
        },
        "Who created Python?": {
            "answer": "Elon Musk",
            "context": "Python was created by Guido van Rossum.",
            "retrieved_ids": ["doc_2"],
        },
        "What is overfitting?": {
            "answer": "I do not know",
            "context": "Python is a programming language.",
            "retrieved_ids": ["doc_2"],
        },
    }

    return responses[question]


def mock_judge(prompt):
    if '"prediction": "Paris"' in prompt:
        scores = {
            "correctness": 1.0,
            "faithfulness": 1.0,
            "relevance": 1.0,
        }

    elif '"prediction": "Elon Musk"' in prompt:
        scores = {
            "correctness": 0.0,
            "faithfulness": 0.0,
            "relevance": 0.8,
        }

    else:
        scores = {
            "correctness": 0.0,
            "faithfulness": 1.0,
            "relevance": 0.3,
        }

    return json.dumps(scores)


def main():
    report = evaluate_rag_pipeline(
        pipeline=mock_pipeline,
        dataset=dataset,
        judge=mock_judge,
    )

    print("\n=== EvalArena RAG Evaluation ===\n")

    print(f"Total Queries: {report['total_queries']}")
    print(f"Exact Match: {report['exact_match']:.2%}")
    print(f"Token F1: {report['token_f1']:.2%}")
    print(f"Correctness: {report['correctness']:.2%}")
    print(f"Faithfulness: {report['faithfulness']:.2%}")
    print(f"Relevance: {report['relevance']:.2%}")
    print(f"Retrieval Hit Rate: {report['retrieval_hit_rate']:.2%}")
    print(f"Average Latency: {report['average_latency_ms']:.4f} ms")

    print("\n=== Failure Diagnosis ===\n")

    for result in report["results"]:
        print(f"Question: {result['question']}")
        print(f"Prediction: {result['prediction']}")
        print(f"Expected: {result['reference']}")
        print(f"Diagnosis: {result['diagnosis']}")
        print("-" * 50)

    print("\n=== Failure Distribution ===\n")

    for diagnosis, count in report["failure_distribution"].items():
        print(f"{diagnosis}: {count}")


if __name__ == "__main__":
    main()
