
import pytest

from evalarena.rag.retrieval_evaluator import (
    precision_at_k,
    recall_at_k,
    hit_rate_at_k,
    reciprocal_rank,
    mean_reciprocal_rank,
    ndcg_at_k,
    evaluate_latency,
    evaluate_retrieval,
)


RETRIEVED = ["A", "B", "C", "D", "E"]
RELEVANT = ["A", "C", "F"]


# Precision

def test_precision_at_k():
    assert precision_at_k(
        RETRIEVED, RELEVANT, 5
    ) == pytest.approx(0.4)


def test_precision_top_two():
    assert precision_at_k(
        RETRIEVED, RELEVANT, 2
    ) == pytest.approx(0.5)


def test_precision_perfect():
    assert precision_at_k(
        ["A", "B"], ["A", "B"], 2
    ) == 1.0


def test_precision_no_matches():
    assert precision_at_k(
        ["A", "B"], ["C"], 2
    ) == 0.0


def test_precision_empty():
    assert precision_at_k([], ["A"], 3) == 0.0


def test_precision_fewer_results_than_k():
    assert precision_at_k(
        ["A"], ["A"], 5
    ) == pytest.approx(0.2)


def test_precision_duplicates():
    assert precision_at_k(
        ["A", "A", "B"], ["A"], 3
    ) == pytest.approx(1 / 3)


# Recall

def test_recall_at_k():
    assert recall_at_k(
        RETRIEVED, RELEVANT, 5
    ) == pytest.approx(2 / 3)


def test_recall_perfect():
    assert recall_at_k(
        ["A", "B", "C"], ["A", "C"], 3
    ) == 1.0


def test_recall_empty_relevant():
    assert recall_at_k(["A"], [], 1) == 0.0


def test_recall_empty_retrieved():
    assert recall_at_k([], ["A"], 3) == 0.0


def test_recall_duplicates():
    assert recall_at_k(
        ["A", "A"], ["A", "B"], 2
    ) == pytest.approx(0.5)


# Hit Rate

def test_hit_rate():
    retrieved = [
        ["A", "B"],
        ["C", "D"],
        ["X", "Y"],
    ]

    relevant = [
        ["A"],
        ["D"],
        ["Z"],
    ]

    assert hit_rate_at_k(
        retrieved, relevant, 2
    ) == pytest.approx(2 / 3)


def test_hit_rate_top_k():
    assert hit_rate_at_k(
        [["A", "B"]], [["B"]], 1
    ) == 0.0


def test_hit_rate_empty():
    assert hit_rate_at_k([], [], 3) == 0.0


# Reciprocal Rank

def test_reciprocal_rank_first():
    assert reciprocal_rank(
        ["A", "B"], ["A"]
    ) == 1.0


def test_reciprocal_rank_second():
    assert reciprocal_rank(
        ["A", "B"], ["B"]
    ) == pytest.approx(0.5)


def test_reciprocal_rank_third():
    assert reciprocal_rank(
        ["A", "B", "C"], ["C"]
    ) == pytest.approx(1 / 3)


def test_reciprocal_rank_no_match():
    assert reciprocal_rank(
        ["A", "B"], ["X"]
    ) == 0.0


def test_reciprocal_rank_empty():
    assert reciprocal_rank([], ["A"]) == 0.0


# MRR

def test_mean_reciprocal_rank():
    retrieved = [
        ["A", "B"],
        ["A", "B"],
        ["X", "Y"],
    ]

    relevant = [
        ["A"],
        ["B"],
        ["Z"],
    ]

    assert mean_reciprocal_rank(
        retrieved, relevant
    ) == pytest.approx(0.5)


def test_mrr_empty():
    assert mean_reciprocal_rank([], []) == 0.0


# NDCG

def test_ndcg_perfect():
    assert ndcg_at_k(
        ["A", "B", "C"], ["A", "B"], 3
    ) == pytest.approx(1.0)


def test_ndcg_imperfect():
    assert ndcg_at_k(
        RETRIEVED, RELEVANT, 5
    ) == pytest.approx(0.703918089)


def test_ndcg_ranking_quality():
    good = ndcg_at_k(
        ["A", "B", "X"], ["A", "B"], 3
    )

    bad = ndcg_at_k(
        ["X", "A", "B"], ["A", "B"], 3
    )

    assert good > bad


def test_ndcg_no_matches():
    assert ndcg_at_k(
        ["X", "Y"], ["A"], 2
    ) == 0.0


def test_ndcg_empty_relevant():
    assert ndcg_at_k(["A"], [], 1) == 0.0


def test_ndcg_duplicates():
    assert ndcg_at_k(
        ["A", "A"], ["A"], 2
    ) == pytest.approx(1.0)


# Input Validation

@pytest.mark.parametrize("metric", [
    precision_at_k,
    recall_at_k,
    ndcg_at_k,
])
@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k(metric, k):
    with pytest.raises(ValueError):
        metric(["A"], ["A"], k)


@pytest.mark.parametrize("metric", [
    hit_rate_at_k,
    evaluate_retrieval,
])
def test_invalid_batch_k(metric):
    with pytest.raises(ValueError):
        metric([["A"]], [["A"]], 0)


def test_mismatched_query_counts():
    with pytest.raises(ValueError):
        mean_reciprocal_rank(
            [["A"], ["B"]], [["A"]]
        )


def test_hit_rate_mismatched_counts():
    with pytest.raises(ValueError):
        hit_rate_at_k(
            [["A"], ["B"]], [["A"]], 1
        )


def test_evaluation_mismatched_counts():
    with pytest.raises(ValueError):
        evaluate_retrieval(
            [["A"], ["B"]], [["A"]], 1
        )


# Latency

def test_evaluate_latency():
    calls = []

    def fake_retriever(query):
        calls.append(query)
        return ["A", "B"]

    queries = ["query one", "query two"]

    result = evaluate_latency(
        fake_retriever, queries
    )

    assert calls == queries
    assert result["total_queries"] == 2
    assert result["average_latency_ms"] >= 0
    assert result["min_latency_ms"] >= 0
    assert result["max_latency_ms"] >= 0

    assert (
        result["min_latency_ms"]
        <= result["average_latency_ms"]
        <= result["max_latency_ms"]
    )


def test_latency_empty_queries():
    result = evaluate_latency(
        lambda query: [], []
    )

    assert result["total_queries"] == 0
    assert result["average_latency_ms"] == 0
    assert result["min_latency_ms"] == 0
    assert result["max_latency_ms"] == 0


# Complete Evaluation

def test_evaluate_retrieval():
    retrieved = [
        ["A", "B"],
        ["X", "C"],
    ]

    relevant = [
        ["A"],
        ["C"],
    ]

    result = evaluate_retrieval(
        retrieved, relevant, 2
    )

    assert result["precision_at_k"] == pytest.approx(0.5)
    assert result["recall_at_k"] == pytest.approx(1.0)
    assert result["hit_rate_at_k"] == pytest.approx(1.0)
    assert result["mrr"] == pytest.approx(0.75)
    assert result["ndcg_at_k"] == pytest.approx(0.8154648768)
    assert result["total_queries"] == 2
    assert result["k"] == 2


def test_evaluation_mrr_respects_k():
    result = evaluate_retrieval(
        [["X", "Y", "A"]], [["A"]], 2
    )

    assert result["mrr"] == 0.0


def test_evaluate_empty():
    result = evaluate_retrieval([], [], 3)

    assert result["precision_at_k"] == 0.0
    assert result["recall_at_k"] == 0.0
    assert result["hit_rate_at_k"] == 0.0
    assert result["mrr"] == 0.0
    assert result["ndcg_at_k"] == 0.0
    assert result["total_queries"] == 0
    assert result["k"] == 3
