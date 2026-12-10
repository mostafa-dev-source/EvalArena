# Creates a small pre-migration Chroma store in the dedicated export environment.

import hashlib
import json
import sys

import chromadb


def create(path: str) -> None:
    client = chromadb.PersistentClient(path=path)
    try:
        docs = client.create_collection(
            "legacy_fixture_documents",
            embedding_function=None,
            metadata={"hnsw:space": "cosine", "embedding_model": "fixture-rag-3"},
        )
        docs.add(
            ids=["iris#0", "other#0"],
            documents=["Iris training", "Other evidence"],
            metadatas=[
                {"source": "iris.txt", "chunk_index": 0},
                {"source": "other.txt", "chunk_index": 0},
            ],
            embeddings=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        )
        memory = client.create_collection(
            "legacy_fixture_memories",
            embedding_function=None,
            metadata={"hnsw:space": "cosine", "embedding_model": "fixture-memory-2", "format": 1},
        )
        text = "Iris experiment"
        tags = {"dataset": "Iris"}
        identifier = hashlib.sha256(
            json.dumps(
                ["sample-session", "reviewer", "experiment", text, tags],
                sort_keys=True,
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        document = {
            "id": identifier,
            "scope": {"session": "sample-session", "agent": "reviewer"},
            "kind": "experiment",
            "text": text,
            "tags": tags,
            "importance": 0.85,
            "created_at": 1700000000.0,
            "expires_at": 1800000000.0,
        }
        memory.add(
            ids=[identifier],
            documents=[json.dumps(document)],
            embeddings=[[1.0, 0.5]],
            metadatas=[
                {
                    "session": "sample-session",
                    "agent": "reviewer",
                    "kind": "experiment",
                    "tag_dataset": "Iris",
                    "expires": 1800000000.0,
                }
            ],
        )
    finally:
        client.close()


if __name__ == "__main__":
    create(sys.argv[1])
