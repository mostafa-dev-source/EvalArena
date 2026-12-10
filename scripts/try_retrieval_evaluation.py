
from evalarena.rag.retrieval_evaluator import (
    evaluate_retrieval,
    evaluate_latency,
)


retrieved_lists = [
    ["A", "B", "C"],
    ["X", "D", "E"],
    ["F", "G", "H"],
]

relevant_lists = [
    ["A", "C"],
    ["D"],
    ["Z"],
]

results = evaluate_retrieval(
    retrieved_lists,
    relevant_lists,
    k=3,
)

print("=== EvalArena Retrieval Evaluation ===")

print(f"Precision@3: {results['precision_at_k']:.2%}")
print(f"Recall@3:    {results['recall_at_k']:.2%}")
print(f"Hit Rate:    {results['hit_rate_at_k']:.2%}")
print(f"MRR:         {results['mrr']:.4f}")
print(f"NDCG@3:      {results['ndcg_at_k']:.4f}")
print(f"Queries:     {results['total_queries']}")
