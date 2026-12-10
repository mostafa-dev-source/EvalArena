# Exports a quiesced Chroma store from a scratch copy using the migration-only environment.

import argparse
import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory


def export_store(source: Path) -> dict:
    try:
        import chromadb
        from chromadb.config import Settings
    except ImportError:
        raise RuntimeError(
            "Install requirements-legacy-vector-export.txt in a dedicated environment."
        ) from None

    if source.is_symlink() or source.is_junction() or not (source / "chroma.sqlite3").is_file():
        raise ValueError("Specify a legacy store directory containing chroma.sqlite3.")
    if any(path.is_symlink() or path.is_junction() for path in source.rglob("*")):
        raise ValueError("Resolve symbolic links and junctions before exporting.")

    collections = []
    # Chroma may run its own schema migrations or update index files on open.
    with TemporaryDirectory(prefix="evalarena-legacy-export-") as temporary:
        snapshot = Path(temporary) / "store"
        shutil.copytree(source, snapshot)
        client = chromadb.PersistentClient(
            path=str(snapshot), settings=Settings(anonymized_telemetry=False)
        )
        try:
            for summary in sorted(client.list_collections(), key=lambda collection: collection.name):
                collection = client.get_collection(summary.name, embedding_function=None)
                metadata = collection.metadata or {}
                configuration = collection.configuration
                index = configuration.get("hnsw") or configuration.get("spann") or {}
                metric = index.get("space", metadata.get("hnsw:space"))
                if metric != "cosine" or not isinstance(metadata.get("embedding_model"), str):
                    raise ValueError(
                        f"Collection {collection.name!r} has unknown embedding model or metric."
                    )
                if metadata.get("hnsw:space", metric) != metric:
                    raise ValueError(f"Collection {collection.name!r} has conflicting distance metrics.")
                size = collection.count()
                records = []
                for start in range(0, size, 500):
                    batch = collection.get(
                        limit=500, offset=start, include=["documents", "metadatas", "embeddings"]
                    )
                    records.extend(
                        {
                            "id": identifier,
                            "document": doc,
                            "metadata": attributes,
                            "embedding": vector.tolist(),
                        }
                        for identifier, doc, attributes, vector in zip(
                            batch["ids"],
                            batch["documents"],
                            batch["metadatas"],
                            batch["embeddings"],
                            strict=True,
                        )
                    )
                if len(records) != size or len({record["id"] for record in records}) != size:
                    raise ValueError(f"Record count or IDs changed while exporting {collection.name!r}.")
                collections.append(
                    {
                        "name": collection.name,
                        "metadata": {**metadata, "hnsw:space": metric},
                        "records": records,
                    }
                )
        finally:
            client.close()
    return {"version": 1, "collections": collections}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="A quiesced legacy Chroma store directory")
    parser.add_argument("output", type=Path, help="A new local JSON file")
    args = parser.parse_args()
    try:
        payload = export_store(args.source)
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            target.write(encoded)
            target.write("\n")
    except (OSError, RuntimeError, ValueError, TypeError) as error:
        parser.exit(1, f"Legacy export failed ({type(error).__name__}): {error}\n")
    print(json.dumps({item["name"]: len(item["records"]) for item in payload["collections"]}))


if __name__ == "__main__":
    main()
