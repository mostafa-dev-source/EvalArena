# Migrating EvalArena vector storage to PostgreSQL

EvalArena previously stored RAG chunks and durable agent memory in embedded ChromaDB 1.5.9. The dependency audit reported unresolved remote-code-execution and authorization advisories. The application now stores both kinds of vectors in the existing PostgreSQL database using pgvector. Chroma is isolated in an optional export environment. See the [security report](platform_security.md).

## Storage and search

Alembic revision `4ac7618b9d12` creates three tables.

| Table | Contents |
| --- | --- |
| `vector_collections` | Collection name, purpose, embedding model, and dimension set by the first write |
| `document_embeddings` | Original chunk ID, source, chunk index, text, JSON metadata, and vector |
| `agent_memory_embeddings` | Owner, session, agent, deterministic memory ID, kind, text, tags, importance, timestamps, and vector |

PostgreSQL's `<=>` operator computes cosine distance, and EvalArena converts it to similarity with `1 - distance`. Retrieval scores every matching row in a collection or memory scope. B-tree indexes restrict the search by collection, source, owner, session, agent, and expiry. The RAG JSONB index supports metadata containment. Collection dimensions can differ, and database constraints tie each stored vector to its collection dimension. HNSW and other approximate indexes are deferred to a workload with measured demand.

The API exposes the same shared knowledge base, with administrator-only indexing and authentication and role checks on access. Durable agent memory uses the current authenticated owner when one is present. Standalone commands use a local CLI namespace. PostgreSQL transaction locks scope concurrent writes, expiration, deduplication, and eviction to one owner, session, and agent. Recent turns and working state live in process and remain available through the existing snapshot interface. A memory snapshot is sensitive and should be treated as the owner's exported data.

## Prepare PostgreSQL 18

Create or select a disposable database for rehearsal. Set `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD` explicitly. Use the PostgreSQL administrator to install pgvector into that database once. Then use the application role to apply and check the schema.

```bash
psql -X -h 127.0.0.1 -p 5434 -U postgres -d evalarena_vector_test \
  -v ON_ERROR_STOP=1 -c 'CREATE EXTENSION IF NOT EXISTS vector'
python -m alembic upgrade head
python -m alembic check
```

A fresh Compose volume enables the extension during PostgreSQL initialization. For a pre-existing PostgreSQL 18 Compose volume, take a backup, select the pgvector-enabled database image from `compose.yaml`, start the database service, and run the administrator command directly in the database container before bringing up application services.

```bash
docker compose --env-file .env.compose up -d db
docker compose --env-file .env.compose exec -T db sh -c \
  'psql -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -c "CREATE EXTENSION IF NOT EXISTS vector"'
docker compose --env-file .env.compose run --rm --no-deps migrate
```

The Compose role used for migrations and application queries is a database-local owner without superuser, database creation, or role creation rights. PostgreSQL 18 retains the existing `/var/lib/postgresql` named-volume mount. Keep legacy volumes for rollback and migration.

## Export and import

1. Stop writers to each legacy store and copy or back it up while quiescent. Record the source path, expected model, and owner. For a Compose volume, mount that volume read-only in a disposable helper and copy the store into a protected local directory.
2. Install the legacy reader into a dedicated, short-lived environment. Point it only at trusted snapshots. It opens a scratch copy because Chroma can update files on open.

   ```bash
   python -m venv /tmp/evalarena-legacy-export
   /tmp/evalarena-legacy-export/bin/python -m pip install -r requirements-legacy-vector-export.txt
   /tmp/evalarena-legacy-export/bin/python -m scripts.export_legacy_vectors vector_store /private/rag-export.json
   ```

3. Return to the regular EvalArena environment. Confirm the destination and dry-run the whole import. The same validations run in both modes, and the dry run rolls the PostgreSQL transaction back.

   ```bash
   python -m scripts.import_legacy_vectors /private/rag-export.json \
     --database evalarena_vector_test --dry-run
   python -m scripts.import_legacy_vectors /private/rag-export.json \
     --database evalarena_vector_test --commit
   ```

4. For a memory export, assign it to an existing PostgreSQL user with `--owner USER_UUID`, or use `--local-memory` for CLI-owned records. Repeat the flag in the commit command. Use `--rename SOURCE=TARGET` for collections that need distinct destination names, including separate legacy directories that reused the same name. Match the destination to the collection name the consumer opens. The RAG API opens `evalarena_documents` by default.
5. Check the reported counts and run the same import again. Previously verified IDs are counted as unchanged. A differing row with the same key fails and rolls back the import. Verify representative queries with the original encoder and check that expired memory stays hidden.

The export preserves original IDs, text, vectors, model names, chunk metadata, and memory scope, lifecycle and tags. Imports check every stored row against its export and compare representative PostgreSQL cosine results with a calculation from the vectors. Unsupported formats, ambiguous ownership, incomplete records, and conflicting data fail explicitly. Expired source records are preserved with their original timestamps and remain invisible to normal reads. Export JSON can contain private documents and memory. Keep it outside Git, use restricted file permissions, and handle it like a database backup.

The default standalone memory store opens `evalarena_agent_memory`. Benchmark collections use `benchmark-embeddinggemma` or `benchmark-hashing-vectorizer-256`. The memory demo uses `agent-demo-` plus the first 24 hex characters of the SHA-256 of the resolved work directory path. Use the benchmark's original embedding model and the same target collection on subsequent runs.

## Backup, rollback, and limits

Before a cutover, keep a quiescent snapshot of the original store and a PostgreSQL custom-format backup using `pg_dump -Fc`. Verify restore into a separate database using `pg_restore` and the same pgvector extension. For a failed cutover, stop writes and point the approved earlier application build at the retained legacy store. Reconcile any PostgreSQL-only writes before allowing the old and new versions to serve writes again. The Alembic downgrade aborts when vector collections are present. Restore an approved backup into a new database when a rollback must reverse populated schema changes.

Exact search scales with the number of candidate vectors. Imports hold a transaction and read the export into memory, so rehearse large stores using realistic sizes and maintenance windows. A model name labels compatibility. A change to the weights, tokenizer, or dimensions requires a new collection or a deliberate re-embedding plan. The built-in RAG encoder uses the all-MiniLM-L6-v2 model. Its files must be available in the configured Hugging Face cache for offline containers. See [Docker and Compose](containerization.md) for cache preparation.
