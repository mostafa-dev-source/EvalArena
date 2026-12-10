
import math

import chromadb
import torch
import torch.nn.functional as F

from evalarena.evaluation.semantic_evaluator import (
    SemanticEvaluator,
)


class ChromaRetriever:

    def __init__(
        self,
        persist_directory="vector_store",
        collection_name="evalarena_documents",
        encoder=None,
        client=None,
    ):

        # Reuse the existing embedding model.
        self.encoder = (
            encoder
            if encoder is not None
            else SemanticEvaluator(device="cpu")
        )

        self.collection_name = collection_name

        # Create a persistent database client.
        self.client = (
            client
            if client is not None
            else chromadb.PersistentClient(
                path=str(persist_directory)
            )
        )

        # Identify the embedding model.
        self.model_name = self.encoder.model_name

        # Create or open the collection.
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            embedding_function=None,
            metadata={
                "hnsw:space": "cosine",
                "embedding_model": self.model_name,
            },
        )

        # Prevent mixing incompatible embedding models.
        metadata = self.collection.metadata or {}

        if metadata.get("embedding_model") != self.model_name:

            raise ValueError(
                "Collection embedding model mismatch."
            )

        if metadata.get("hnsw:space") != "cosine":

            raise ValueError(
                "Collection must use cosine distance."
            )

    def is_indexed(self):

        # Check whether the database contains documents.
        return self.collection.count() > 0

    def _encode(self, texts):

        # Load the embedding model when needed.
        if not self.encoder.is_loaded():
            self.encoder.load()

        embeddings = self.encoder.encode(texts)

        # Validate the generated embeddings.
        if not isinstance(embeddings, torch.Tensor):
            raise ValueError("Invalid embeddings.")

        if embeddings.ndim != 2:
            raise ValueError("Invalid embedding dimensions.")

        if embeddings.shape[0] != len(texts):
            raise ValueError("Embedding count mismatch.")

        if embeddings.shape[1] == 0:
            raise ValueError("Empty embedding dimensions.")

        embeddings = embeddings.detach().float()

        if not torch.isfinite(embeddings).all():
            raise ValueError("Invalid embedding values.")

        if (embeddings.norm(dim=1) == 0).any():
            raise ValueError("Zero embedding detected.")

        # Normalize and convert vectors to Python lists.
        embeddings = F.normalize(
            embeddings,
            dim=1,
        )

        return embeddings.cpu().tolist()

    def _validate_chunks(self, chunks):

        # Validate the collection of chunks.
        if not isinstance(chunks, (list, tuple)):
            raise ValueError("Invalid chunks.")

        if not chunks:
            raise ValueError("Chunks cannot be empty.")

        seen_ids = set()

        for chunk in chunks:

            if not isinstance(chunk, dict):
                raise ValueError("Invalid chunk.")

            for field in ("id", "source", "text"):

                value = chunk.get(field)

                if not isinstance(value, str):
                    raise ValueError(
                        f"Invalid chunk field: {field}"
                    )

                if not value.strip():
                    raise ValueError(
                        f"Empty chunk field: {field}"
                    )

            if chunk["id"] in seen_ids:
                raise ValueError("Duplicate chunk ID.")

            seen_ids.add(chunk["id"])

            index = chunk.get("chunk_index", 0)

            if type(index) is not int or index < 0:
                raise ValueError("Invalid chunk index.")

    def index(self, chunks):

        self._validate_chunks(chunks)

        # Extract document text.
        texts = [
            chunk["text"]
            for chunk in chunks
        ]

        # Generate document embeddings.
        embeddings = self._encode(texts)

        ids = [
            chunk["id"]
            for chunk in chunks
        ]

        metadatas = [
            {
                "source": chunk["source"],
                "chunk_index": chunk.get("chunk_index", 0),
            }

            for chunk in chunks
        ]

        # Insert new records or update existing records.
        self.collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
        )

        # Return database statistics.
        return {
            "total_chunks": self.collection.count(),
            "indexed_chunks": len(chunks),
            "embedding_dimension": len(embeddings[0]),
            "collection": self.collection_name,
        }

    def retrieve(
        self,
        query,
        top_k=3,
        min_score=0.0,
        source=None,
    ):

        # Check whether documents exist.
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

        # Optionally filter by document source.
        where = None

        if source is not None:

            if not isinstance(source, str) or not source.strip():
                raise ValueError("Invalid source.")

            where = {"source": source}

        # Generate the query embedding.
        query_embedding = self._encode([query])

        # Search the vector database.
        response = self.collection.query(
            query_embeddings=query_embedding,
            n_results=min(
                top_k,
                self.collection.count(),
            ),
            where=where,
            include=[
                "documents",
                "metadatas",
                "distances",
            ],
        )

        results = []

        # Convert database records into RAG results.
        for chunk_id, text, metadata, distance in zip(
            response["ids"][0],
            response["documents"][0],
            response["metadatas"][0],
            response["distances"][0],
        ):

            # Convert cosine distance to similarity.
            score = max(
                -1.0,
                min(1.0, 1.0 - float(distance)),
            )

            if score < min_score:
                continue

            results.append({
                "id": chunk_id,
                "source": metadata["source"],
                "chunk_index": metadata["chunk_index"],
                "text": text,
                "score": score,
            })

        # Return results from highest to lowest similarity.
        results.sort(
            key=lambda result: result["score"],
            reverse=True,
        )

        return results

    def delete_document(self, source):

        # Validate the document source.
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Invalid source.")

        # Find all chunks belonging to the document.
        records = self.collection.get(
            where={"source": source},
            include=[],
        )

        ids = records["ids"]

        # Remove matching chunks.
        if ids:
            self.collection.delete(ids=ids)

        return len(ids)

    def get_collection_info(self):

        # Return database information.
        return {
            "collection": self.collection_name,
            "total_chunks": self.collection.count(),
            "embedding_model": self.model_name,
            "distance_metric": "cosine",
        }
