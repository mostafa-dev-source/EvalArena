# Adds pgvector storage for the knowledge base and durable agent memory.

from alembic import op

revision = "4ac7618b9d12"
down_revision = "7e2ef86938b1"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # Extension installation belongs to the database administrator, including on existing volumes.
    op.execute("""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_extension WHERE extname = 'vector')
               OR to_regtype('vector') IS NULL THEN
                RAISE EXCEPTION 'A database administrator must install vector in the application search path';
            END IF;
        END $$;
    """)
    op.execute("""
        CREATE TABLE vector_collections (
            id uuid PRIMARY KEY,
            purpose text NOT NULL,
            name text NOT NULL,
            embedding_model text NOT NULL,
            dimension integer,
            CONSTRAINT uq_vector_collections_purpose UNIQUE (purpose, name),
            CONSTRAINT uq_vector_collections_id UNIQUE (id, dimension),
            CONSTRAINT ck_vector_collections_purpose CHECK (purpose IN ('rag', 'memory')),
            CONSTRAINT ck_vector_collections_identity CHECK (name <> '' AND embedding_model <> ''),
            CONSTRAINT ck_vector_collections_dimension CHECK (dimension BETWEEN 1 AND 16000)
        );
    """)
    op.execute("""
        CREATE TABLE document_embeddings (
            collection_id uuid NOT NULL,
            id text NOT NULL,
            dimension integer NOT NULL,
            source text NOT NULL,
            chunk_index integer NOT NULL,
            content text NOT NULL,
            attributes jsonb NOT NULL,
            embedding vector NOT NULL,
            PRIMARY KEY (collection_id, id),
            CONSTRAINT fk_document_embeddings_collection_id_vector_collections
                FOREIGN KEY (collection_id, dimension) REFERENCES vector_collections (id, dimension)
                ON DELETE CASCADE,
            CONSTRAINT ck_document_embeddings_dimension CHECK (vector_dims(embedding) = dimension),
            CONSTRAINT ck_document_embeddings_nonzero CHECK (vector_norm(embedding) > 0),
            CONSTRAINT ck_document_embeddings_chunk
                CHECK (id <> '' AND source <> '' AND content <> '' AND chunk_index >= 0),
            CONSTRAINT ck_document_embeddings_attributes CHECK (jsonb_typeof(attributes) = 'object')
        );
    """)
    op.execute("""
        CREATE TABLE agent_memory_embeddings (
            collection_id uuid NOT NULL,
            owner text NOT NULL,
            session text NOT NULL,
            agent text NOT NULL,
            id text NOT NULL,
            dimension integer NOT NULL,
            kind text NOT NULL,
            content text NOT NULL,
            tags jsonb NOT NULL,
            importance double precision NOT NULL,
            created_at double precision NOT NULL,
            expires_at double precision,
            embedding vector NOT NULL,
            PRIMARY KEY (collection_id, owner, session, agent, id),
            CONSTRAINT fk_agent_memory_embeddings_collection_id_vector_collections
                FOREIGN KEY (collection_id, dimension) REFERENCES vector_collections (id, dimension)
                ON DELETE CASCADE,
            CONSTRAINT ck_agent_memory_embeddings_dimension CHECK (vector_dims(embedding) = dimension),
            CONSTRAINT ck_agent_memory_embeddings_nonzero CHECK (vector_norm(embedding) > 0),
            CONSTRAINT ck_agent_memory_embeddings_record CHECK (id ~ '^[a-f0-9]{64}$' AND content <> ''),
            CONSTRAINT ck_agent_memory_embeddings_kind
                CHECK (kind IN ('semantic', 'episode', 'experiment', 'summary', 'evaluation', 'weakness')),
            CONSTRAINT ck_agent_memory_embeddings_lifecycle
                CHECK (importance BETWEEN 0 AND 1 AND created_at >= 0 AND created_at < 'Infinity'::float8
                    AND (expires_at IS NULL OR (expires_at > created_at AND expires_at < 'Infinity'::float8))),
            CONSTRAINT ck_agent_memory_embeddings_tags CHECK (jsonb_typeof(tags) = 'object')
        );
    """)
    op.create_index("ix_document_embeddings_source", "document_embeddings", ["collection_id", "source"])
    op.create_index(
        "ix_document_embeddings_attributes",
        "document_embeddings",
        ["attributes"],
        postgresql_using="gin",
    )
    op.create_index(
        "ix_agent_memory_embeddings_expiry",
        "agent_memory_embeddings",
        ["collection_id", "owner", "session", "agent", "expires_at"],
    )


def downgrade() -> None:
    op.execute(
        "LOCK TABLE document_embeddings, agent_memory_embeddings, vector_collections IN ACCESS EXCLUSIVE MODE"
    )
    op.execute("""
        DO $$
        BEGIN
            IF EXISTS (SELECT 1 FROM vector_collections) THEN
                RAISE EXCEPTION 'Vector collections exist; keep this schema or restore an approved backup';
            END IF;
        END $$;
    """)
    op.drop_table("agent_memory_embeddings")
    op.drop_table("document_embeddings")
    op.drop_table("vector_collections")
