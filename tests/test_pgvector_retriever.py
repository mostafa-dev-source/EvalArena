# Exercises the PostgreSQL retriever through its public interface.

from unittest.mock import MagicMock

import pytest
import torch

from evalarena.rag.pgvector_retriever import (
    PgVectorRetriever,
)
from evalarena.rag.pipeline import (
    RAGPipeline,
)


@pytest.fixture
def chunks():

    return [
        {
            "id": "training.txt#0",
            "source": "training.txt",
            "chunk_index": 0,
            "text": "Neural network training",
        },
        {
            "id": "evaluation.txt#0",
            "source": "evaluation.txt",
            "chunk_index": 0,
            "text": "Hallucination detection",
        },
        {
            "id": "models.txt#0",
            "source": "models.txt",
            "chunk_index": 0,
            "text": "Language models",
        },
    ]


@pytest.fixture
def encoder():

    # Create a predictable embedding model.
    model = MagicMock()

    model.model_name = "test-embedding-model"
    model.is_loaded.return_value = True

    vectors = {
        "Neural network training": [1.0, 0.0, 0.0],
        "Hallucination detection": [0.0, 1.0, 0.0],
        "Language models": [0.0, 0.0, 1.0],
        "Detect hallucinations": [0.0, 1.0, 0.0],
        "Updated training": [1.0, 0.0, 0.0],
    }

    def fake_encode(texts):

        return torch.tensor(
            [
                vectors.get(
                    text,
                    [1.0, 0.0, 0.0],
                )
                for text in texts
            ],
            dtype=torch.float32,
        )

    model.encode.side_effect = fake_encode

    return model


@pytest.fixture
def retriever(encoder, vector_collection):
    return PgVectorRetriever(collection_name=vector_collection, encoder=encoder)


@pytest.fixture
def indexed_retriever(retriever, chunks):

    retriever.index(chunks)

    return retriever


def test_rechunk_replaces_only_supplied_sources(indexed_retriever, chunks):
    source = chunks[0]
    stale = {**source, "id": "training.txt#1", "chunk_index": 1}
    indexed_retriever.index([stale])
    assert indexed_retriever.get_collection_info()["total_chunks"] == 4
    result = indexed_retriever.replace_documents([{**source, "text": "Updated training"}])
    assert result["total_chunks"] == 3
    hits = indexed_retriever.retrieve("Updated training", source=source["source"])
    assert [hit["id"] for hit in hits] == [source["id"]]
    assert hits[0]["text"] == "Updated training"


# Test collection creation.
def test_creation(retriever):

    assert not retriever.is_indexed()

    assert retriever.get_collection_info()["total_chunks"] == 0


# Test indexing documents.
def test_indexing(retriever, chunks):

    result = retriever.index(chunks)

    assert result["total_chunks"] == 3
    assert result["embedding_dimension"] == 3

    assert retriever.is_indexed()


# Test empty indexing.
def test_empty_index(retriever):

    with pytest.raises(ValueError):
        retriever.index([])


# Test duplicate chunk IDs.
def test_duplicate_ids(retriever, chunks):

    with pytest.raises(ValueError):
        retriever.index(
            [
                chunks[0],
                chunks[0],
            ]
        )


# Test missing chunk fields.
def test_missing_fields(retriever):

    with pytest.raises(ValueError):
        retriever.index([{"text": "Hello"}])


# Test invalid chunk types.
def test_invalid_chunk(retriever):

    with pytest.raises(ValueError):
        retriever.index([123])


# Test invalid chunk indices.
@pytest.mark.parametrize(
    "index",
    [-1, 1.5, "0", True],
)
def test_invalid_chunk_index(
    retriever,
    chunks,
    index,
):

    chunks[0]["chunk_index"] = index

    with pytest.raises(ValueError):
        retriever.index(chunks)


# Test updating existing records.
def test_upsert(indexed_retriever, chunks):

    indexed_retriever.index(chunks)

    assert indexed_retriever.get_collection_info()["total_chunks"] == 3


# Test updating document content.
def test_update_document(
    indexed_retriever,
    chunks,
):

    updated = dict(chunks[0])

    updated["text"] = "Updated training"

    indexed_retriever.index([updated])

    (record,) = indexed_retriever.retrieve("Updated training", source=updated["source"])
    assert record["id"] == updated["id"]
    assert record["text"] == "Updated training"

    assert indexed_retriever.get_collection_info()["total_chunks"] == 3


# Test retrieval before indexing.
def test_empty_retrieval(retriever):

    with pytest.raises(RuntimeError):
        retriever.retrieve("Hello")


# Test similarity ranking.
def test_retrieval(indexed_retriever):

    results = indexed_retriever.retrieve(
        "Detect hallucinations",
        top_k=3,
    )

    assert results[0]["id"] == "evaluation.txt#0"

    assert results[0]["score"] == pytest.approx(
        1.0,
        abs=1e-5,
    )


# Test top-k retrieval.
def test_top_k(indexed_retriever):

    results = indexed_retriever.retrieve(
        "Detect hallucinations",
        top_k=1,
    )

    assert len(results) == 1


# Test top-k larger than the collection.
def test_large_top_k(indexed_retriever):

    results = indexed_retriever.retrieve(
        "Detect hallucinations",
        top_k=100,
        min_score=-1.0,
    )

    assert len(results) == 3


# Test minimum similarity filtering.
def test_minimum_score(indexed_retriever):

    results = indexed_retriever.retrieve(
        "Detect hallucinations",
        top_k=3,
        min_score=0.5,
    )

    assert len(results) == 1

    assert results[0]["source"] == "evaluation.txt"


# Test source filtering.
def test_source_filter(indexed_retriever):

    results = indexed_retriever.retrieve(
        "Detect hallucinations",
        top_k=3,
        min_score=-1.0,
        source="training.txt",
    )

    assert len(results) == 1

    assert results[0]["source"] == "training.txt"


# Test nonexistent sources.
def test_missing_source(indexed_retriever):

    results = indexed_retriever.retrieve(
        "Hello",
        source="missing.txt",
    )

    assert results == []


# Test invalid queries.
@pytest.mark.parametrize(
    "query",
    ["", " ", None, 123],
)
def test_invalid_query(indexed_retriever, query):

    with pytest.raises(ValueError):
        indexed_retriever.retrieve(query)


# Test invalid top-k settings.
@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5, True],
)
def test_invalid_top_k(indexed_retriever, top_k):

    with pytest.raises(ValueError):
        indexed_retriever.retrieve(
            "Hello",
            top_k=top_k,
        )


# Test invalid similarity thresholds.
@pytest.mark.parametrize(
    "score",
    [-2, 2, float("nan"), float("inf")],
)
def test_invalid_score(indexed_retriever, score):

    with pytest.raises(ValueError):
        indexed_retriever.retrieve(
            "Hello",
            min_score=score,
        )


# Test invalid source filters.
@pytest.mark.parametrize(
    "source",
    ["", " ", 123],
)
def test_invalid_source(indexed_retriever, source):

    with pytest.raises(ValueError):
        indexed_retriever.retrieve(
            "Hello",
            source=source,
        )


# Test deleting a document.
def test_delete_document(indexed_retriever):

    deleted = indexed_retriever.delete_document("training.txt")

    assert deleted == 1

    assert indexed_retriever.get_collection_info()["total_chunks"] == 2


# Test deleting all chunks of a document.
def test_delete_multiple_chunks(
    indexed_retriever,
    chunks,
):

    extra = dict(chunks[0])

    extra["id"] = "training.txt#1"
    extra["chunk_index"] = 1

    indexed_retriever.index([extra])

    deleted = indexed_retriever.delete_document("training.txt")

    assert deleted == 2

    assert indexed_retriever.get_collection_info()["total_chunks"] == 2


# Test deleting nonexistent documents.
def test_delete_missing(indexed_retriever):

    deleted = indexed_retriever.delete_document("missing.txt")

    assert deleted == 0


# Test collection information.
def test_collection_info(indexed_retriever):

    info = indexed_retriever.get_collection_info()

    assert info["total_chunks"] == 3

    assert info["distance_metric"] == "cosine"

    assert info["embedding_model"] == "test-embedding-model"


# Test invalid embedding values.
def test_invalid_embeddings(retriever, chunks):

    retriever.encoder.encode.side_effect = None

    retriever.encoder.encode.return_value = torch.tensor([[float("nan"), 0.0, 0.0]] * 3)

    with pytest.raises(ValueError):
        retriever.index(chunks)


# Test zero embeddings.
def test_zero_embeddings(retriever, chunks):

    retriever.encoder.encode.side_effect = None

    retriever.encoder.encode.return_value = torch.zeros(3, 3)

    with pytest.raises(ValueError):
        retriever.index(chunks)


# Test reopening an existing persistent collection.
def test_persistence(vector_collection, encoder, chunks):
    first = PgVectorRetriever(collection_name=vector_collection, encoder=encoder)
    first.index(chunks)

    second = PgVectorRetriever(collection_name=vector_collection, encoder=encoder)
    assert second.is_indexed()

    assert second.get_collection_info()["total_chunks"] == 3

    results = second.retrieve(
        "Detect hallucinations",
        top_k=1,
    )

    assert results[0]["source"] == "evaluation.txt"


# Test incompatible embedding models.
def test_embedding_model_mismatch(
    retriever,
    encoder,
):

    encoder.model_name = "different-model"

    with pytest.raises(ValueError):
        PgVectorRetriever(
            collection_name=retriever.collection_name,
            encoder=encoder,
        )


def test_metadata_dimension_and_collection_isolation(
    indexed_retriever, vector_collection, chunks, encoder
):
    private = PgVectorRetriever(collection_name=f"{vector_collection}_other", encoder=encoder)
    enhanced = {**chunks[0], "metadata": {"chapter": "training", "enabled": True}}
    indexed_retriever.index([enhanced])
    assert indexed_retriever.retrieve("Updated training", metadata={"enabled": False}) == []
    (result,) = indexed_retriever.retrieve("Updated training", metadata={"enabled": True})
    assert result["id"] == enhanced["id"]
    assert result["score"] == pytest.approx(1)
    assert not private.is_indexed()
    encoder.encode.side_effect = lambda texts: torch.tensor([[1.0, 0.0] for _ in texts])
    assert private.index(chunks)["embedding_dimension"] == 2
    with pytest.raises(ValueError, match="dimension mismatch"):
        indexed_retriever.retrieve("Training")
    with pytest.raises(ValueError, match="dimension mismatch"):
        indexed_retriever.index(chunks)
    assert indexed_retriever.get_collection_info()["total_chunks"] == 3


# Test integration with our existing RAG pipeline.
def test_rag_integration(indexed_retriever):

    generator = MagicMock()

    generator.generate.return_value = "EvalArena uses NLI. [Source 1]"

    pipeline = RAGPipeline(
        retriever=indexed_retriever,
        generator=generator,
    )

    result = pipeline.ask(
        "Detect hallucinations",
        top_k=1,
    )

    assert result["status"] == "Generated"

    assert result["sources"][0]["source"] == "evaluation.txt"

    assert result["answer"] == ("EvalArena uses NLI. [Source 1]")


# Test ingestion through the RAG pipeline.
def test_rag_ingestion(
    retriever,
    tmp_path,
):

    (tmp_path / "test.txt").write_text(
        "Neural network training",
        encoding="utf-8",
    )

    pipeline = RAGPipeline(
        retriever=retriever,
        generator=MagicMock(),
    )

    result = pipeline.ingest(tmp_path)

    assert result["total_documents"] == 1

    assert result["total_chunks"] == 1

    assert retriever.is_indexed()
