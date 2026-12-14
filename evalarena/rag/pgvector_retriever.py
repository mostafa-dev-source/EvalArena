# Indexes and retrieves RAG document chunks using PostgreSQL and exact cosine search.

import json
import math
from uuid import UUID

import torch
from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from evalarena.database.connection import session_scope
from evalarena.database.models.vector_store import DocumentEmbedding
from evalarena.database.repositories.vector_repository import (
    VectorRepository,
    similarity,
    validate_embedding,
)
from evalarena.evaluation.semantic_evaluator import SemanticEvaluator

DEFAULT_COLLECTION = "evalarena_documents"


class PgVectorRetriever:
    def __init__(self, collection_name: str = DEFAULT_COLLECTION, encoder=None):
        self.encoder = encoder if encoder is not None else SemanticEvaluator(device="cpu")
        self.collection_name = collection_name
        self.model_name = self.encoder.model_name
        with session_scope() as session:
            self.collection_id = VectorRepository(session).collection(
                "rag", collection_name, self.model_name
            )

    def _count(self, session: Session) -> int:
        return session.execute(
            select(func.count())
            .select_from(DocumentEmbedding)
            .where(DocumentEmbedding.collection_id == self.collection_id)
        ).scalar_one()

    def is_indexed(self) -> bool:
        exists = (
            select(DocumentEmbedding.id)
            .where(DocumentEmbedding.collection_id == self.collection_id)
            .exists()
        )
        with session_scope() as session:
            return bool(session.scalar(select(exists)))

    def _encode(self, texts: list[str]) -> list[list[float]]:
        if not self.encoder.is_loaded():
            self.encoder.load()
        embeddings = self.encoder.encode(texts)
        if not isinstance(embeddings, torch.Tensor) or embeddings.ndim != 2:
            raise ValueError("Invalid embeddings or embedding dimensions.")
        if embeddings.shape[0] != len(texts) or embeddings.shape[1] == 0:
            raise ValueError("Invalid embedding count or dimension.")
        # Normalize in float64 to avoid overflowing or underflowing float32 norms.
        vectors = embeddings.detach().to(device="cpu", dtype=torch.float64)
        norms = vectors.norm(dim=1, keepdim=True)
        if (norms == 0).any() or not torch.isfinite(norms).all():
            raise ValueError("Zero embedding or invalid embedding values.")
        return [validate_embedding(vector) for vector in (vectors / norms).tolist()]

    @staticmethod
    def _validate_chunks(chunks) -> None:
        if not isinstance(chunks, (list, tuple)) or not chunks:
            raise ValueError("Chunks must be a nonempty list or tuple.")
        seen_ids = set()
        for chunk in chunks:
            if not isinstance(chunk, dict):
                raise ValueError("Invalid chunk.")
            for field in ("id", "source", "text"):
                value = chunk.get(field)
                if not isinstance(value, str) or not value.strip() or "\x00" in value:
                    raise ValueError(f"Invalid chunk field: {field}")
            if chunk["id"] in seen_ids:
                raise ValueError("Duplicate chunk ID.")
            seen_ids.add(chunk["id"])
            index = chunk.get("chunk_index", 0)
            if type(index) is not int or not 0 <= index <= 2147483647:
                raise ValueError("Invalid chunk index.")
            PgVectorRetriever._validate_metadata(chunk.get("metadata", {}))

    @staticmethod
    def _validate_metadata(metadata: dict) -> None:
        if not isinstance(metadata, dict):
            raise ValueError("Metadata must be a JSON object.")
        try:
            json.dumps(metadata, allow_nan=False)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid vector metadata.") from error

    @staticmethod
    def _row(collection_id: UUID, chunk: dict, embedding: list[float]) -> dict:
        return {
            "collection_id": collection_id,
            "id": chunk["id"],
            "source": chunk["source"],
            "chunk_index": chunk.get("chunk_index", 0),
            "content": chunk["text"],
            "attributes": chunk.get("metadata", {}),
            "embedding": embedding,
            "dimension": len(embedding),
        }

    def replace_documents(self, chunks) -> dict:
        """Replace full snapshots of the supplied sources in one locked transaction."""
        return self.index(chunks, replace_sources=True)

    def index(self, chunks, *, replace_sources: bool = False) -> dict:
        self._validate_chunks(chunks)
        if len(chunks) > 10000:
            raise ValueError("Chunk budget exceeded")
        embeddings = self._encode([chunk["text"] for chunk in chunks])
        dimension = len(embeddings[0])
        with session_scope() as session:
            repository = VectorRepository(session)
            repository.lock(self.collection_id)
            repository.check_dimension(self.collection_id, dimension, initialize=True)
            if replace_sources:
                session.execute(
                    delete(DocumentEmbedding).where(
                        DocumentEmbedding.collection_id == self.collection_id,
                        DocumentEmbedding.source.in_({c["source"] for c in chunks}),
                        DocumentEmbedding.id.not_in([c["id"] for c in chunks]),
                    )
                )
            statement = insert(DocumentEmbedding)
            session.execute(
                statement.on_conflict_do_update(
                    index_elements=[DocumentEmbedding.collection_id, DocumentEmbedding.id],
                    set_={
                        key: statement.excluded[key]
                        for key in (
                            "source",
                            "chunk_index",
                            "content",
                            "attributes",
                            "embedding",
                        )
                    },
                ),
                [
                    self._row(self.collection_id, chunk, embedding)
                    for chunk, embedding in zip(chunks, embeddings, strict=True)
                ],
            )
            return {
                "total_chunks": self._count(session),
                "indexed_chunks": len(chunks),
                "embedding_dimension": dimension,
                "collection": self.collection_name,
            }

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        min_score: float = 0.0,
        source: str | None = None,
        *,
        metadata: dict | None = None,
    ) -> list[dict]:
        if not self.is_indexed():
            raise RuntimeError("Index documents first.")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")
        if type(top_k) is not int or top_k < 1:
            raise ValueError("Invalid top_k.")
        if not math.isfinite(min_score) or not -1 <= min_score <= 1:
            raise ValueError("Invalid minimum score.")
        if source is not None:
            self._validate_source(source)
        if metadata is not None:
            self._validate_metadata(metadata)

        embedding = self._encode([query])[0]
        table = DocumentEmbedding
        score = similarity(table.embedding, embedding)
        statement = select(
            table.id, table.source, table.chunk_index, table.content, score.label("score")
        )
        statement = statement.where(table.collection_id == self.collection_id, score >= min_score)
        if source is not None:
            statement = statement.where(table.source == source)
        if metadata:
            statement = statement.where(table.attributes.contains(metadata))
        with session_scope() as session:
            VectorRepository(session).check_dimension(self.collection_id, len(embedding))
            rows = session.execute(
                statement.order_by(score.desc(), table.id).limit(min(top_k, 2**63 - 1))
            )
            return [
                {
                    "id": row.id,
                    "source": row.source,
                    "chunk_index": row.chunk_index,
                    "text": row.content,
                    "score": row.score,
                }
                for row in rows
            ]

    @staticmethod
    def _validate_source(source: str) -> None:
        if not isinstance(source, str) or not source.strip() or "\x00" in source:
            raise ValueError("Invalid source.")

    def delete_document(self, source: str) -> int:
        self._validate_source(source)
        with session_scope() as session:
            VectorRepository(session).lock(self.collection_id)
            rows = session.execute(
                delete(DocumentEmbedding)
                .where(
                    DocumentEmbedding.collection_id == self.collection_id,
                    DocumentEmbedding.source == source,
                )
                .returning(DocumentEmbedding.id)
            )
            return len(rows.all())

    def get_collection_info(self) -> dict:
        with session_scope() as session:
            return {
                "collection": self.collection_name,
                "total_chunks": self._count(session),
                "embedding_model": self.model_name,
                "distance_metric": "cosine",
            }
