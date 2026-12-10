
from pathlib import Path
from threading import Lock

from evalarena.rag.pipeline import RAGPipeline
from evalarena.rag.chroma_retriever import ChromaRetriever
from evalarena.rag.generator import OllamaGenerator

from evalarena.api.schemas.rag import (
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
        persist_directory="vector_store",
        model_name="qwen2.5:3b",
        pipeline=None,
    ):

        self.document_directory = Path(
            document_directory
        )

        self.persist_directory = persist_directory
        self.model_name = model_name

        self.pipeline = pipeline

        self.lock = Lock()

    def _get_pipeline(self):

        # Reuse the pipeline after initialization.
        if self.pipeline is None:

            retriever = ChromaRetriever(
                persist_directory=self.persist_directory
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
