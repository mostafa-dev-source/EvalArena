
from pathlib import Path
from threading import Lock

from evalarena.rag.pipeline import RAGPipeline
from evalarena.rag.pgvector_retriever import DEFAULT_COLLECTION, PgVectorRetriever
from evalarena.rag.generator import OllamaGenerator

from evalarena.api.schemas.rag import (
    RankedEvidence,
    RAGQueryRequest,
    RAGQueryResponse,
    RAGIndexRequest,
)


class KnowledgeBaseEmptyError(RuntimeError):
    pass


class RAGService:

    def __init__(
        self,
        document_directory="documents",
        collection_name=DEFAULT_COLLECTION,
        model_name="qwen2.5:3b",
        pipeline=None,
    ):

        self.document_directory = Path(
            document_directory
        )

        self.collection_name = collection_name
        self.model_name = model_name

        self.pipeline = pipeline

        self.lock = Lock()

    def _get_pipeline(self):

        # Reuse the pipeline after initialization.
        if self.pipeline is None:

            retriever = PgVectorRetriever(
                collection_name=self.collection_name
            )

            generator = OllamaGenerator(
                model_name=self.model_name
            )

            self.pipeline = RAGPipeline(
                retriever=retriever,
                generator=generator,
            )

        return self.pipeline

    def get_info(self):

        with self.lock:

            pipeline = self._get_pipeline()

            return {
                **pipeline.retriever.get_collection_info(),
                "generator_model": self.model_name,
                "indexed": pipeline.retriever.is_indexed(),
            }

    def index(self, request: RAGIndexRequest):

        if request.overlap >= request.chunk_size:

            raise ValueError(
                "Overlap must be smaller than chunk size."
            )

        with self.lock:

            pipeline = self._get_pipeline()

            # Reuse the existing ingestion engine.
            return pipeline.ingest(
                directory=self.document_directory,
                chunk_size=request.chunk_size,
                overlap=request.overlap,
            )

    def rank(self, request: RAGQueryRequest) -> RankedEvidence:
        with self.lock:
            pipeline = self._get_pipeline()
            if not pipeline.retriever.is_indexed():
                raise KnowledgeBaseEmptyError("Index documents first.")
            chunks, info, elapsed = pipeline.retrieve_evidence(
                request.question, request.top_k, request.min_score
            )
            return RankedEvidence(
                chunk_ids=[chunk["id"] for chunk in chunks],
                retrieval_time=elapsed,
                quarantined_count=info["quarantined_count"],
                omitted_for_budget=info["omitted_for_budget"],
            )

    def query(
        self,
        request: RAGQueryRequest,
    ) -> RAGQueryResponse:

        with self.lock:

            pipeline = self._get_pipeline()

            if not pipeline.retriever.is_indexed():

                raise KnowledgeBaseEmptyError(
                    "Index documents first."
                )

            # Reuse the existing RAG workflow.
            result = pipeline.ask(
                question=request.question,
                top_k=request.top_k,
                min_score=request.min_score,
            )

            # Return only the public response fields.
            return RAGQueryResponse.model_validate(
                result
            )
