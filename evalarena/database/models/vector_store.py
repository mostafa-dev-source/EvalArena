# Defines persistent vector collections, RAG chunks, and scoped agent memories.

from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, Double, ForeignKeyConstraint, Index, Text, UniqueConstraint
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from evalarena.database.base import Base


class VectorCollection(Base):
    __tablename__ = "vector_collections"
    __table_args__ = (
        UniqueConstraint("purpose", "name"),
        UniqueConstraint("id", "dimension"),
        CheckConstraint("purpose IN ('rag', 'memory')", name="purpose"),
        CheckConstraint("name <> '' AND embedding_model <> ''", name="identity"),
        CheckConstraint("dimension BETWEEN 1 AND 16000", name="dimension"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    purpose: Mapped[str] = mapped_column(Text)
    name: Mapped[str] = mapped_column(Text)
    embedding_model: Mapped[str] = mapped_column(Text)
    dimension: Mapped[int | None]


class DocumentEmbedding(Base):
    __tablename__ = "document_embeddings"
    __table_args__ = (
        ForeignKeyConstraint(
            ["collection_id", "dimension"],
            ["vector_collections.id", "vector_collections.dimension"],
            ondelete="CASCADE",
        ),
        CheckConstraint("vector_dims(embedding) = dimension", name="dimension"),
        CheckConstraint("vector_norm(embedding) > 0", name="nonzero"),
        CheckConstraint(
            "id <> '' AND source <> '' AND content <> '' AND chunk_index >= 0", name="chunk"
        ),
        CheckConstraint("jsonb_typeof(attributes) = 'object'", name="attributes"),
        Index("ix_document_embeddings_source", "collection_id", "source"),
        Index("ix_document_embeddings_attributes", "attributes", postgresql_using="gin"),
    )

    collection_id: Mapped[UUID] = mapped_column(primary_key=True)
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    dimension: Mapped[int]
    source: Mapped[str] = mapped_column(Text)
    chunk_index: Mapped[int]
    content: Mapped[str] = mapped_column(Text)
    attributes: Mapped[dict] = mapped_column(JSONB)
    embedding: Mapped[list[float]] = mapped_column(Vector())


class AgentMemoryEmbedding(Base):
    __tablename__ = "agent_memory_embeddings"
    __table_args__ = (
        ForeignKeyConstraint(
            ["collection_id", "dimension"],
            ["vector_collections.id", "vector_collections.dimension"],
            ondelete="CASCADE",
        ),
        CheckConstraint("vector_dims(embedding) = dimension", name="dimension"),
        CheckConstraint("vector_norm(embedding) > 0", name="nonzero"),
        CheckConstraint("id ~ '^[a-f0-9]{64}$' AND content <> ''", name="record"),
        CheckConstraint(
            "kind IN ('semantic', 'episode', 'experiment', 'summary', 'evaluation', 'weakness')",
            name="kind",
        ),
        CheckConstraint(
            "importance BETWEEN 0 AND 1 AND created_at >= 0 AND created_at < 'Infinity'::float8 "
            "AND (expires_at IS NULL OR (expires_at > created_at AND expires_at < 'Infinity'::float8))",
            name="lifecycle",
        ),
        CheckConstraint("jsonb_typeof(tags) = 'object'", name="tags"),
        Index(
            "ix_agent_memory_embeddings_expiry",
            "collection_id",
            "owner",
            "session",
            "agent",
            "expires_at",
        ),
    )

    collection_id: Mapped[UUID] = mapped_column(primary_key=True)
    owner: Mapped[str] = mapped_column(Text, primary_key=True)
    session: Mapped[str] = mapped_column(Text, primary_key=True)
    agent: Mapped[str] = mapped_column(Text, primary_key=True)
    id: Mapped[str] = mapped_column(Text, primary_key=True)
    dimension: Mapped[int]
    kind: Mapped[str] = mapped_column(Text)
    content: Mapped[str] = mapped_column(Text)
    tags: Mapped[dict] = mapped_column(JSONB)
    importance: Mapped[float] = mapped_column(Double)
    created_at: Mapped[float] = mapped_column(Double)
    expires_at: Mapped[float | None] = mapped_column(Double)
    embedding: Mapped[list[float]] = mapped_column(Vector())
