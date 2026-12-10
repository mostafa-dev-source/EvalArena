# Runs the persistent PostgreSQL RAG example.

import sys
from pathlib import Path

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    from evalarena.rag.pgvector_retriever import PgVectorRetriever
    from evalarena.rag.pipeline import RAGPipeline

    print("=== EvalArena Persistent RAG ===")

    # Open the persistent vector database.
    retriever = PgVectorRetriever()

    # Connect PostgreSQL retrieval to the existing pipeline.
    pipeline = RAGPipeline(retriever=retriever)

    # Index documents only when the database is empty.
    if not retriever.is_indexed():
        print("\nCreating document index...")

        info = pipeline.ingest(
            directory="documents",
            chunk_size=50,
            overlap=10,
        )

        for key, value in info.items():
            print(f"{key}: {value}")

    else:
        print("\nExisting vector database loaded.")

        print("Skipping document indexing.")

    # Display collection statistics.
    print("\n=== Database Information ===")

    info = retriever.get_collection_info()

    for key, value in info.items():
        print(f"{key}: {value}")

    print("\nCommands:")
    print("  exit  - Close application")
    print("  stats - Show database information")

    # Start the question-answering loop.
    while True:
        question = input("\nQuestion: ").strip()

        if not question:
            continue

        if question.lower() == "exit":
            break

        if question.lower() == "stats":
            for key, value in retriever.get_collection_info().items():
                print(f"{key}: {value}")

            continue

        try:
            # Retrieve documents and generate an answer.
            result = pipeline.ask(
                question=question,
                top_k=3,
                min_score=0.3,
            )

        except (RuntimeError, ValueError) as error:
            print("Error:", error)

            continue

        print("\nAnswer:")

        print(result["answer"])

        print("\nStatus:", result["status"])

        # Display the retrieved documents.
        print("\n=== Sources ===")

        for source in result["sources"]:
            print(f"{source['reference']}: {source['source']} (Score: {source['score']:.4f})")

        # Display performance measurements.
        print("\n=== Performance ===")

        print(f"Retrieval: {result['retrieval_time'] * 1000:.2f} ms")

        print(f"Generation: {result['generation_time']:.2f} seconds")

        print(f"Total: {result['total_time']:.2f} seconds")


if __name__ == "__main__":
    main()
