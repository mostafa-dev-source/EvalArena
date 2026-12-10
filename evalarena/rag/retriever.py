
import math

import torch
import torch.nn.functional as F

from evalarena.evaluation.semantic_evaluator import (
    SemanticEvaluator,
)


class VectorRetriever:

    def __init__(self, encoder=None):

        # Reuse our existing embedding evaluator.
        self.encoder = (
            encoder
            if encoder is not None
            else SemanticEvaluator(device="cpu")
        )

        self.chunks = []
        self.embeddings = None

    def is_indexed(self):

        return (
            self.embeddings is not None
            and len(self.chunks) > 0
        )

    def index(self, chunks):

        # Validate the document chunks.
        if not isinstance(chunks, (list, tuple)):
            raise ValueError("Invalid chunks.")

        if not chunks:
            raise ValueError("Chunks cannot be empty.")

        seen_ids = set()

        for chunk in chunks:

            if not isinstance(chunk, dict):
                raise ValueError("Invalid chunk.")

            for key in ("id", "source", "text"):

                if key not in chunk:
                    raise ValueError(
                        f"Missing chunk field: {key}"
                    )

                if not isinstance(chunk[key], str):
                    raise ValueError("Invalid chunk field.")

                if not chunk[key].strip():
                    raise ValueError("Empty chunk field.")

            if chunk["id"] in seen_ids:
                raise ValueError("Duplicate chunk ID.")

            seen_ids.add(chunk["id"])

        # Load the embedding model if necessary.
        if not self.encoder.is_loaded():
            self.encoder.load()

        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        # Generate document embeddings.
        embeddings = self.encoder.encode(texts)

        if not isinstance(embeddings, torch.Tensor):
            raise ValueError("Invalid embeddings.")

        if embeddings.ndim != 2:
            raise ValueError("Embeddings must be two-dimensional.")

        if embeddings.shape[0] != len(chunks):
            raise ValueError("Embedding count mismatch.")

        if embeddings.shape[1] == 0:
            raise ValueError("Empty embedding dimensions.")

        embeddings = embeddings.detach().float()

        if not torch.isfinite(embeddings).all():
            raise ValueError("Invalid embedding values.")

        if (embeddings.norm(dim=1) == 0).any():
            raise ValueError("Zero document embedding.")

        # Normalize vectors for cosine similarity.
        embeddings = F.normalize(
            embeddings,
            dim=1,
        )

        # Store the completed index.
        self.chunks = [
            dict(chunk)
            for chunk in chunks
        ]

        self.embeddings = embeddings

        return {
            "total_chunks": len(self.chunks),
            "embedding_dimension": embeddings.shape[1],
        }

    def retrieve(
        self,
        query,
        top_k=3,
        min_score=0.0,
    ):

        # Check that an index exists.
        if not self.is_indexed():
            raise RuntimeError("Index documents first.")

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if type(top_k) is not int or top_k < 1:
            raise ValueError("Invalid top_k.")

        if not math.isfinite(min_score):
            raise ValueError("Invalid minimum score.")

        if not -1 <= min_score <= 1:
            raise ValueError("Invalid minimum score.")

        # Generate the query embedding.
        query_embedding = self.encoder.encode(
            [query]
        )

        if query_embedding.shape != (
            1,
            self.embeddings.shape[1],
        ):
            raise ValueError("Query embedding shape mismatch.")

        query_embedding = query_embedding.to(
            device=self.embeddings.device,
            dtype=self.embeddings.dtype,
        )

        if not torch.isfinite(query_embedding).all():
            raise ValueError("Invalid query embedding.")

        if query_embedding.norm().item() == 0:
            raise ValueError("Zero query embedding.")

        query_embedding = F.normalize(
            query_embedding,
            dim=1,
        )

        # Calculate cosine similarity.
        scores = torch.matmul(
            self.embeddings,
            query_embedding.squeeze(0),
        ).clamp(-1.0, 1.0)

        # Rank all document chunks.
        ranked_indices = sorted(
            range(len(self.chunks)),
            key=lambda index: scores[index].item(),
            reverse=True,
        )

        results = []

        for index in ranked_indices:

            score = float(scores[index].item())

            if score < min_score:
                continue

            result = dict(self.chunks[index])

            result["score"] = score

            results.append(result)

            if len(results) >= top_k:
                break

        return results
