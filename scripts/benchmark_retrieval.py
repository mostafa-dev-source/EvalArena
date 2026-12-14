# Compare exact cosine cutoffs, query rewrites and lexical reranking without touching a database.
import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from evalarena.evaluation.grounding import words
from evalarena.rag.chunker import chunk_documents
from evalarena.rag.document_loader import load_documents
from evalarena.rag.retrieval_evaluator import evaluate_retrieval
from evalarena.rag.retriever import VectorRetriever

QUERIES = {
    "dev": [
        ("What is fine-tuning?", "training"),
        ("How is hallucination detected?", "evaluation"),
        ("What is EvalArena?", "evalarena"),
        ("How can training stop early?", "training"),
        ("What is the price of Bitcoin?", None),
        ("Who founded EvalArena?", None),
    ],
    "held": [
        ("What framework trains neural networks?", "training"),
        ("How are semantic scores computed?", "evaluation"),
        ("What experiment metrics are tracked?", "evalarena"),
        ("Which factual labels can a claim receive?", "evaluation"),
        ("Where can I buy concert tickets?", None),
        ("What GPU does EvalArena require?", None),
    ],
}


def experiment(retriever, split):
    queries = QUERIES[split]
    results = {}
    for rewrite in (False, True):
        rankings: list[dict] = []
        for query, target in queries:
            start = perf_counter()
            hits = retriever.retrieve(("EvalArena " if rewrite else "") + query, top_k=3, min_score=-1)
            rankings.append(
                {
                    "query": query,
                    "relevant": [target + ".txt"] if target else [],
                    "seconds": perf_counter() - start,
                    "hits": [
                        (
                            h["source"],
                            h["score"],
                            len(words(query) & words(h["text"])) / max(1, len(words(query))),
                        )
                        for h in hits
                    ],
                }
            )
        scores = []
        for cutoff in (0.2, 0.25, 0.3, 0.4, 0.5):
            for rerank in (False, True):
                for k in (1, 3):
                    actual = []
                    gold = []
                    negatives = []
                    for row in rankings:
                        hits = [h for h in row["hits"] if h[1] >= cutoff]
                        if rerank:
                            hits.sort(key=lambda h: 0.8 * h[1] + 0.2 * h[2], reverse=True)
                        ids = [h[0] for h in hits[:k]]
                        if row["relevant"]:
                            actual.append(ids)
                            gold.append(row["relevant"])
                        else:
                            negatives.append(bool(ids))
                    scores.append(
                        {
                            "cutoff": cutoff,
                            "rerank": rerank,
                            **evaluate_retrieval(actual, gold, k),
                            "misses": sum(
                                not set(a) & set(b) for a, b in zip(actual, gold, strict=True)
                            ),
                            "irrelevant_hits": sum(
                                len(set(a) - set(b)) for a, b in zip(actual, gold, strict=True)
                            ),
                            "unanswerable": len(negatives),
                            "false_positives": sum(negatives),
                        }
                    )
        results["prefixed" if rewrite else "original"] = {"rankings": rankings, "scores": scores}
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("outputs/retrieval.json"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    retriever = VectorRetriever()
    meta = retriever.index(chunk_documents(load_documents("documents")))
    result = {
        "index": meta,
        "encoder": retriever.encoder.model_name,
        **{split: experiment(retriever, split) for split in QUERIES},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
