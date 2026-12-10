# Preserves the old module entry point for the persistent RAG example.

if __package__:
    from scripts.run_pgvector_rag import main
else:
    from run_pgvector_rag import main

if __name__ == "__main__":
    main()
