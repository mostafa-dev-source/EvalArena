
import pytest
import torch

from unittest.mock import MagicMock, patch

from evalarena.rag.document_loader import (
    load_documents,
)

from evalarena.rag.chunker import (
    chunk_text,
    chunk_documents,
)

from evalarena.rag.retriever import (
    VectorRetriever,
)

from evalarena.rag.generator import (
    OllamaGenerator,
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
            "text": "Neural network training",
        },
        {
            "id": "evaluation.txt#0",
            "source": "evaluation.txt",
            "text": "Hallucination detection",
        },
        {
            "id": "models.txt#0",
            "source": "models.txt",
            "text": "Language models",
        },
    ]


@pytest.fixture
def encoder():

    # Create a fake embedding model.
    model = MagicMock()

    model.is_loaded.return_value = True

    vectors = {
        "Neural network training": [1.0, 0.0, 0.0],
        "Hallucination detection": [0.0, 1.0, 0.0],
        "Language models": [0.0, 0.0, 1.0],
        "How to detect hallucinations?": [0.0, 1.0, 0.0],
    }

    def fake_encode(texts):

        return torch.tensor(
            [
                vectors.get(text, [1.0, 0.0, 0.0])
                for text in texts
            ],
            dtype=torch.float32,
        )

    model.encode.side_effect = fake_encode

    return model


@pytest.fixture
def retriever(encoder, chunks):

    instance = VectorRetriever(
        encoder=encoder
    )

    instance.index(chunks)

    return instance


@pytest.fixture
def generator():

    model = MagicMock()

    model.generate.return_value = (
        "EvalArena uses NLI. [Source 1]"
    )

    return model


@pytest.fixture
def pipeline(retriever, generator):

    return RAGPipeline(
        retriever=retriever,
        generator=generator,
    )


# Test document loading.
def test_load_documents(tmp_path):

    (tmp_path / "test.txt").write_text(
        "EvalArena",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0]["text"] == "EvalArena"
    assert documents[0]["source"] == "test.txt"


# Test recursive document loading.
def test_recursive_loading(tmp_path):

    folder = tmp_path / "nested"
    folder.mkdir()

    (folder / "test.txt").write_text(
        "AI",
        encoding="utf-8",
    )

    documents = load_documents(tmp_path)

    assert documents[0]["source"] == "nested/test.txt"


# Test empty documents.
def test_empty_documents(tmp_path):

    (tmp_path / "empty.txt").write_text(
        "",
        encoding="utf-8",
    )

    assert load_documents(tmp_path) == []


# Test missing directories.
def test_missing_directory(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_documents(
            tmp_path / "missing"
        )


# Test ignoring unsupported files.
def test_unsupported_files(tmp_path):

    (tmp_path / "test.csv").write_text(
        "data",
        encoding="utf-8",
    )

    assert load_documents(tmp_path) == []


# Test document chunking.
def test_chunk_text():

    chunks = chunk_text(
        "one two three four five six",
        chunk_size=3,
        overlap=0,
    )

    assert chunks == [
        "one two three",
        "four five six",
    ]


# Test overlapping chunks.
def test_chunk_overlap():

    chunks = chunk_text(
        "one two three four five",
        chunk_size=3,
        overlap=1,
    )

    assert chunks == [
        "one two three",
        "three four five",
    ]


# Test short documents.
def test_short_document():

    assert chunk_text(
        "Hello AI",
        chunk_size=10,
        overlap=2,
    ) == ["Hello AI"]


# Test empty text.
def test_empty_text():

    assert chunk_text("") == []


# Test invalid chunk sizes.
@pytest.mark.parametrize(
    "size",
    [0, -1, 1.5],
)
def test_invalid_chunk_size(size):

    with pytest.raises(ValueError):

        chunk_text(
            "Hello",
            chunk_size=size,
            overlap=0,
        )


# Test invalid overlap.
@pytest.mark.parametrize(
    "overlap",
    [-1, 3, 4, 1.5],
)
def test_invalid_overlap(overlap):

    with pytest.raises(ValueError):

        chunk_text(
            "Hello",
            chunk_size=3,
            overlap=overlap,
        )


# Test chunk source preservation.
def test_chunk_sources():

    documents = [
        {
            "source": "test.txt",
            "text": "one two three four",
        }
    ]

    chunks = chunk_documents(
        documents,
        chunk_size=2,
        overlap=0,
    )

    assert len(chunks) == 2

    assert chunks[0]["id"] == "test.txt#0"
    assert chunks[1]["id"] == "test.txt#1"

    assert chunks[0]["source"] == "test.txt"


# Test vector index creation.
def test_index_creation(retriever):

    assert retriever.is_indexed()

    assert retriever.embeddings.shape == (3, 3)


# Test normalized embeddings.
def test_normalized_index(retriever):

    assert torch.allclose(
        retriever.embeddings.norm(dim=1),
        torch.ones(3),
    )


# Test empty index.
def test_empty_index(encoder):

    retriever = VectorRetriever(encoder)

    with pytest.raises(ValueError):
        retriever.index([])


# Test duplicate IDs.
def test_duplicate_ids(encoder, chunks):

    retriever = VectorRetriever(encoder)

    with pytest.raises(ValueError):

        retriever.index(
            [chunks[0], chunks[0]]
        )


# Test missing chunk fields.
def test_missing_chunk_fields(encoder):

    retriever = VectorRetriever(encoder)

    with pytest.raises(ValueError):

        retriever.index([
            {"text": "Hello"}
        ])


# Test retrieval before indexing.
def test_unindexed_retrieval(encoder):

    retriever = VectorRetriever(encoder)

    with pytest.raises(RuntimeError):
        retriever.retrieve("Hello")


# Test retrieval ranking.
def test_retrieval_ranking(retriever):

    results = retriever.retrieve(
        "How to detect hallucinations?",
        top_k=3,
    )

    assert results[0]["id"] == "evaluation.txt#0"

    assert results[0]["score"] == pytest.approx(1.0)


# Test top-k retrieval.
def test_top_k(retriever):

    results = retriever.retrieve(
        "How to detect hallucinations?",
        top_k=1,
    )

    assert len(results) == 1


# Test large top-k values.
def test_large_top_k(retriever):

    results = retriever.retrieve(
        "How to detect hallucinations?",
        top_k=100,
    )

    assert len(results) == 3


# Test minimum similarity filtering.
def test_minimum_score(retriever):

    results = retriever.retrieve(
        "How to detect hallucinations?",
        top_k=3,
        min_score=0.5,
    )

    assert len(results) == 1

    assert results[0]["source"] == "evaluation.txt"


# Test invalid queries.
@pytest.mark.parametrize(
    "query",
    ["", " ", None, 123],
)
def test_invalid_query(retriever, query):

    with pytest.raises(ValueError):
        retriever.retrieve(query)


# Test invalid top-k settings.
@pytest.mark.parametrize(
    "top_k",
    [0, -1, 1.5],
)
def test_invalid_top_k(retriever, top_k):

    with pytest.raises(ValueError):

        retriever.retrieve(
            "Hello",
            top_k=top_k,
        )


# Test invalid similarity thresholds.
@pytest.mark.parametrize(
    "score",
    [-2, 2, float("nan"), float("inf")],
)
def test_invalid_score(retriever, score):

    with pytest.raises(ValueError):

        retriever.retrieve(
            "Hello",
            min_score=score,
        )


# Test the Ollama generator.
def test_ollama_generation():

    response = MagicMock()

    response.json.return_value = {
        "response": "Generated answer"
    }

    with patch(
        "evalarena.rag.generator.requests.post",
        return_value=response,
    ) as request:

        generator = OllamaGenerator()

        result = generator.generate("Question")

    assert result == "Generated answer"

    assert request.call_args.kwargs["json"]["stream"] is False


# Test invalid generator prompts.
def test_empty_prompt():

    generator = OllamaGenerator()

    with pytest.raises(ValueError):
        generator.generate("")


# Test prompt construction.
def test_prompt_construction(pipeline, chunks):

    prompt = pipeline.build_prompt(
        "What is hallucination detection?",
        chunks,
    )

    assert "Hallucination detection" in prompt
    assert "[Source 2]" in prompt
    assert "Do not invent facts" in prompt
    assert "What is hallucination detection?" in prompt


# Test the complete RAG pipeline.
def test_pipeline(pipeline):

    result = pipeline.ask(
        "How to detect hallucinations?"
    )

    assert result["status"] == "Generated"

    assert result["answer"] == (
        "EvalArena uses NLI. [Source 1]"
    )

    assert len(result["sources"]) == 1

    assert (
        result["sources"][0]["source"]
        == "evaluation.txt"
    )


# Test source references.
def test_source_references(pipeline):

    result = pipeline.ask(
        "How to detect hallucinations?"
    )

    assert (
        result["sources"][0]["reference"]
        == "Source 1"
    )


# Test performance measurements.
def test_pipeline_timing(pipeline):

    result = pipeline.ask(
        "How to detect hallucinations?"
    )

    assert result["retrieval_time"] >= 0
    assert result["generation_time"] >= 0

    assert result["total_time"] >= (
        result["retrieval_time"]
        + result["generation_time"]
    )


# Test missing evidence handling.
def test_no_evidence(pipeline, generator):

    pipeline.retriever.retrieve = MagicMock(
        return_value=[]
    )

    result = pipeline.ask("Unknown question")

    assert result["status"] == "No Evidence"
    assert result["sources"] == []
    assert result["generation_time"] == 0.0

    generator.generate.assert_not_called()


# Test document ingestion.
def test_ingestion(
    tmp_path,
    encoder,
    generator,
):

    (tmp_path / "test.txt").write_text(
        "Neural network training",
        encoding="utf-8",
    )

    pipeline = RAGPipeline(
        retriever=VectorRetriever(encoder),
        generator=generator,
    )

    result = pipeline.ingest(tmp_path)

    assert result["total_documents"] == 1
    assert result["total_chunks"] == 1
    assert result["embedding_dimension"] == 3


# Test empty ingestion.
def test_empty_ingestion(pipeline, tmp_path):

    with pytest.raises(ValueError):
        pipeline.ingest(tmp_path)


# Test invalid questions.
@pytest.mark.parametrize(
    "question",
    ["", " ", None, 123],
)
def test_invalid_question(pipeline, question):

    with pytest.raises(ValueError):
        pipeline.ask(question)
