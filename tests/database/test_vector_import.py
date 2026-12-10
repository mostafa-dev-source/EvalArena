# Verifies legacy RAG and memory data preservation, rollback, and repeat imports.

import pytest
from sqlalchemy import select

from evalarena.agents.memory import MemoryRecord, PgVectorMemory, Scope, memory_id
from evalarena.database.connection import session_scope
from evalarena.database.migration.vector_importer import VectorExport, import_vectors
from evalarena.database.models.vector_store import VectorCollection

pytestmark = [pytest.mark.postgresql, pytest.mark.usefixtures("vector_database")]


def legacy_export() -> VectorExport:
    scope = Scope(session="imported", agent="reviewer")
    record = MemoryRecord(
        id=memory_id(scope, "episode", "Review of Iris", {"dataset": "Iris"}),
        scope=scope,
        kind="episode",
        text="Review of Iris",
        tags={"dataset": "Iris"},
        created_at=1000.0,
        expires_at=2000.0,
        importance=0.9,
    )
    return VectorExport.model_validate(
        {
            "version": 1,
            "collections": [
                {
                    "name": "old-documents",
                    "metadata": {"embedding_model": "rag-fixture", "hnsw:space": "cosine"},
                    "records": [
                        {
                            "id": "doc-a",
                            "document": "First document",
                            "embedding": [1.0, 0.0, 0.0],
                            "metadata": {
                                "source": "notes.txt",
                                "chunk_index": 0,
                                "visibility": "shared",
                            },
                        },
                        {
                            "id": "doc-b",
                            "document": "Second document",
                            "embedding": [0.0, 0.0, 1.0],
                            "metadata": {"source": "notes.txt", "chunk_index": 1},
                        },
                    ],
                },
                {
                    "name": "old-memory",
                    "metadata": {
                        "embedding_model": "memory-fixture",
                        "hnsw:space": "cosine",
                        "format": 1,
                    },
                    "records": [
                        {
                            "id": record.id,
                            "document": record.model_dump_json(),
                            "embedding": [2.0, 1.0],
                            "metadata": {
                                "session": "imported",
                                "agent": "reviewer",
                                "kind": "episode",
                                "expires": 2000.0,
                                "tag_dataset": "Iris",
                            },
                        },
                    ],
                },
            ],
        }
    )


def test_import_dry_run_idempotency_and_retained_lifecycle(vector_collection):
    source = legacy_export()
    documents, memory = f"{vector_collection}_rag", f"{vector_collection}_memory"
    names = {"old-documents": documents, "old-memory": memory}
    with session_scope() as session:
        report = import_vectors(session, source, names, memory_owner="")
        assert report[documents] == {
            "source_records": 2,
            "imported": 2,
            "unchanged": 0,
            "extra": 0,
            "probes": 2,
        }
        assert report[memory]["imported"] == 1
        session.rollback()
    with session_scope() as session:
        assert (
            session.scalar(select(VectorCollection).where(VectorCollection.name.in_(names.values())))
            is None
        )
        assert import_vectors(session, source, names, memory_owner="")[memory]["imported"] == 1
    with session_scope() as session:
        report = import_vectors(session, source, names, memory_owner="")
        assert report[memory]["unchanged"] == 1
        assert report[documents]["unchanged"] == 2
        assert report[memory]["imported"] == report[documents]["imported"] == 0
    scope = Scope(session="imported", agent="reviewer")
    store = PgVectorMemory(
        lambda texts: [[2.0, 1.0] for _ in texts],
        model="memory-fixture",
        collection=memory,
        clock=lambda: 1500.0,
    )
    (hit,) = store.search(scope, "Iris", k=1, weight=0.15, tags={"dataset": "Iris"})
    assert hit.record.id == source.collections[1].records[0].id
    assert (hit.record.created_at, hit.record.expires_at, hit.record.importance) == (1000.0, 2000.0, 0.9)
    assert hit.similarity == pytest.approx(1)
    assert store.records(Scope(session="imported", agent="default")) == []
    store.clock = lambda: 2000.0
    assert store.records(scope) == []


def test_import_conflict_rolls_back_other_collections(vector_collection):
    export = legacy_export()
    names = {"old-documents": f"{vector_collection}_rag", "old-memory": f"{vector_collection}_memory"}
    with session_scope() as session:
        import_vectors(session, export, names, memory_owner="")
    export.collections[0].records[0].document = "Different content for the same ID"
    new_memory = f"{vector_collection}_before_rag"
    with pytest.raises(ValueError, match="conflicts"):
        with session_scope() as session:
            import_vectors(session, export, {**names, "old-memory": new_memory}, memory_owner="")
    with session_scope() as session:
        assert (
            session.scalar(select(VectorCollection).where(VectorCollection.name == new_memory)) is None
        )
        with pytest.raises(ValueError, match="Explicitly assign memory"):
            import_vectors(session, export, names)
