
from evalarena.rag.pipeline import (
    RAGPipeline,
)


def main():

    print("=== EvalArena RAG Assistant ===")

    # Initialize the pipeline.
    pipeline = RAGPipeline()

    print("\nIndexing documents...")

    # Load and index the knowledge base.
    info = pipeline.ingest(
        directory="documents",
        chunk_size=50,
        overlap=10,
    )

    print("\n=== Knowledge Base ===")

    for key, value in info.items():

        print(f"{key}: {value}")

    print("\nType 'exit' to stop.")

    # Start an interactive question-answering loop.
    while True:

        question = input("\nQuestion: ").strip()

        if question.lower() == "exit":
            break

        if not question:
            continue

        try:

            result = pipeline.ask(
                question=question,
                top_k=3,
                min_score=0.3,
            )

        except RuntimeError as error:

            print("Error:", error)

            continue

        # Display the generated answer.
        print("\nAnswer:")

        print(result["answer"])

        print("\nStatus:", result["status"])

        # Display retrieved sources.
        print("\n=== Retrieved Sources ===")

        for source in result["sources"]:

            print(
                f'{source["reference"]}: '
                f'{source["source"]} '
                f'(Similarity: {source["score"]:.4f})'
            )

        # Display performance metrics.
        print("\n=== Performance ===")

        print(
            f'Retrieval: '
            f'{result["retrieval_time"] * 1000:.2f} ms'
        )

        print(
            f'Generation: '
            f'{result["generation_time"]:.2f} seconds'
        )

        print(
            f'Total: '
            f'{result["total_time"]:.2f} seconds'
        )


if __name__ == "__main__":
    main()
