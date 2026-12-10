
import math
import time


def precision_at_k(retrieved, relevant, k):
    if k <= 0:
        raise ValueError("k must be greater than zero")

    retrieved_at_k = set(retrieved[:k])
    relevant = set(relevant)

    matches = retrieved_at_k & relevant

    return len(matches) / k


def recall_at_k(retrieved, relevant, k):
    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant = set(relevant)

    if not relevant:
        return 0.0

    retrieved_at_k = set(retrieved[:k])
    matches = retrieved_at_k & relevant

    return len(matches) / len(relevant)


def hit_rate_at_k(retrieved_lists, relevant_lists, k):
    if k <= 0:
        raise ValueError("k must be greater than zero")

    if len(retrieved_lists) != len(relevant_lists):
        raise ValueError("Query counts must match")

    if not retrieved_lists:
        return 0.0

    hits = 0

    for retrieved, relevant in zip(
        retrieved_lists, relevant_lists
    ):
        matches = set(retrieved[:k]) & set(relevant)

        if matches:
            hits += 1

    return hits / len(retrieved_lists)


def reciprocal_rank(retrieved, relevant):
    relevant = set(relevant)

    for rank, document in enumerate(retrieved, start=1):
        if document in relevant:
            return 1.0 / rank

    return 0.0


def mean_reciprocal_rank(retrieved_lists, relevant_lists):
    if len(retrieved_lists) != len(relevant_lists):
        raise ValueError("Query counts must match")

    if not retrieved_lists:
        return 0.0

    scores = []

    for retrieved, relevant in zip(
        retrieved_lists, relevant_lists
    ):
        score = reciprocal_rank(retrieved, relevant)
        scores.append(score)

    return sum(scores) / len(scores)


def ndcg_at_k(retrieved, relevant, k):
    if k <= 0:
        raise ValueError("k must be greater than zero")

    relevant = set(relevant)

    if not relevant:
        return 0.0

    dcg = 0.0
    seen = set()

    for rank, document in enumerate(
        retrieved[:k], start=1
    ):
        if document in relevant and document not in seen:
            dcg += 1.0 / math.log2(rank + 1)
            seen.add(document)

    ideal_count = min(len(relevant), k)

    idcg = sum(
        1.0 / math.log2(rank + 1)
        for rank in range(1, ideal_count + 1)
    )

    return dcg / idcg if idcg else 0.0


def evaluate_latency(retriever, queries):
    latencies = []

    for query in queries:
        start = time.perf_counter()

        retriever(query)

        end = time.perf_counter()

        latency_ms = (end - start) * 1000
        latencies.append(latency_ms)

    if not latencies:
        return {
            "total_queries": 0,
            "average_latency_ms": 0.0,
            "min_latency_ms": 0.0,
            "max_latency_ms": 0.0,
        }

    return {
        "total_queries": len(latencies),
        "average_latency_ms": sum(latencies) / len(latencies),
        "min_latency_ms": min(latencies),
        "max_latency_ms": max(latencies),
    }


def evaluate_retrieval(retrieved_lists, relevant_lists, k):
    if k <= 0:
        raise ValueError("k must be greater than zero")

    if len(retrieved_lists) != len(relevant_lists):
        raise ValueError("Query counts must match")

    total_queries = len(retrieved_lists)

    if total_queries == 0:
        return {
            "precision_at_k": 0.0,
            "recall_at_k": 0.0,
            "hit_rate_at_k": 0.0,
            "mrr": 0.0,
            "ndcg_at_k": 0.0,
            "total_queries": 0,
            "k": k,
        }

    precision_scores = []
    recall_scores = []
    ndcg_scores = []

    for retrieved, relevant in zip(
        retrieved_lists, relevant_lists
    ):
        precision_scores.append(
            precision_at_k(retrieved, relevant, k)
        )

        recall_scores.append(
            recall_at_k(retrieved, relevant, k)
        )

        ndcg_scores.append(
            ndcg_at_k(retrieved, relevant, k)
        )

    truncated_results = [
        retrieved[:k]
        for retrieved in retrieved_lists
    ]

    return {
        "precision_at_k": (
            sum(precision_scores) / total_queries
        ),
        "recall_at_k": (
            sum(recall_scores) / total_queries
        ),
        "hit_rate_at_k": hit_rate_at_k(
            retrieved_lists, relevant_lists, k
        ),
        "mrr": mean_reciprocal_rank(
            truncated_results, relevant_lists
        ),
        "ndcg_at_k": (
            sum(ndcg_scores) / total_queries
        ),
        "total_queries": total_queries,
        "k": k,
    }
