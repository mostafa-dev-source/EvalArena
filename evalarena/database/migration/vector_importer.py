# Imports and verifies legacy vector exports in one PostgreSQL transaction.

import json
import math
from collections import Counter
from typing import Literal, cast
from uuid import UUID

from pydantic import BaseModel, ConfigDict, JsonValue
from sqlalchemy import Table, select
from sqlalchemy.engine import RowMapping
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from evalarena.agents.memory import MemoryRecord, memory_row
from evalarena.database.models.vector_store import AgentMemoryEmbedding, DocumentEmbedding
from evalarena.database.repositories.vector_repository import (
    VectorRepository,
    similarity,
    validate_embedding,
)


class ExportRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    id: str
    document: str
    metadata: dict[str, JsonValue]
    embedding: list[float]


class ExportCollection(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str
    metadata: dict[str, JsonValue]
    records: list[ExportRecord]


class VectorExport(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    version: Literal[1]
    collections: list[ExportCollection]


def _document_row(collection_id: UUID, record: ExportRecord, embedding: list[float]) -> dict:
    attributes = dict(record.metadata)
    source = attributes.pop("source", None)
    index = attributes.pop("chunk_index", None)
    if not isinstance(source, str) or not source.strip() or type(index) is not int or index < 0:
        raise ValueError("Invalid legacy RAG source or chunk index.")
    return {
        "collection_id": collection_id,
        "id": record.id,
        "source": source,
        "chunk_index": index,
        "content": record.document,
        "attributes": attributes,
        "embedding": embedding,
        "dimension": len(embedding),
    }


def _memory_row(collection_id: UUID, owner: str, record: ExportRecord, embedding: list[float]) -> dict:
    memory = MemoryRecord.model_validate_json(record.document)
    metadata = {
        "session": memory.scope.session,
        "agent": memory.scope.agent,
        "kind": memory.kind,
        "expires": memory.expires_at if memory.expires_at is not None else 1e30,
        **{f"tag_{key}": value for key, value in memory.tags.items()},
    }
    if record.id != memory.id or record.metadata != metadata:
        raise ValueError("Legacy memory ID or metadata disagrees with its document.")
    identity = {
        "collection_id": collection_id,
        "owner": owner,
        "session": memory.scope.session,
        "agent": memory.scope.agent,
    }
    return memory_row(identity, memory, embedding)


def _matches(row: RowMapping, expected: dict) -> bool:
    for key, value in expected.items():
        actual = row[key]
        if key == "embedding":
            # PostgreSQL renders float32 components using round-trip decimal text.
            actual = validate_embedding(actual)
        if isinstance(value, dict):
            actual, value = (json.dumps(item, sort_keys=True) for item in (actual, value))
        if actual != value:
            return False
    return True


def _verify_search(
    session: Session,
    table: Table,
    predicates: list[ColumnElement[bool]],
    rows: list[RowMapping],
    probes: list[dict],
) -> int:
    for probe in probes:
        query = probe["embedding"]
        scores = {
            row["id"]: sum(a * b for a, b in zip(row["embedding"], query, strict=True))
            / (math.hypot(*row["embedding"]) * math.hypot(*query))
            for row in rows
        }
        expected = sorted(scores.values(), reverse=True)[:3]
        score = similarity(table.c.embedding, query)
        actual = session.execute(
            select(table.c.id, score)
            .where(*predicates)
            .order_by(score.desc(), table.c.id)
            .limit(len(expected))
        ).all()
        if len(actual) != len(expected) or any(
            not math.isclose(value, reference, abs_tol=2e-5)
            or not math.isclose(value, scores[identifier], abs_tol=2e-5)
            for (identifier, value), reference in zip(actual, expected, strict=True)
        ):
            raise ValueError(
                "Representative PostgreSQL cosine results differ from the exported vectors."
            )
    return len(probes)


def import_vectors(
    session: Session, export: VectorExport, renames: dict[str, str], *, memory_owner: str | None = None
) -> dict[str, dict[str, int]]:
    """Verify and stage the entire export. The caller commits or rolls back."""
    names = [collection.name for collection in export.collections]
    if len(set(names)) != len(names) or set(renames) - set(names):
        raise ValueError("Duplicate collections or unknown collection rename.")
    targets = [renames.get(name, name) for name in names]
    if len(set(targets)) != len(targets):
        raise ValueError("Multiple source collections map to one target.")

    repository = VectorRepository(session)
    report = {}
    # Consistent lock ordering also makes concurrent runs of this importer safe.
    for raw, target in sorted(zip(export.collections, targets, strict=True), key=lambda item: item[1]):
        model = raw.metadata.get("embedding_model")
        if not isinstance(model, str) or raw.metadata.get("hnsw:space") != "cosine":
            raise ValueError(f"Collection {raw.name!r} is missing a cosine metric or model.")
        format_version = raw.metadata.get("format")
        if format_version is not None and (type(format_version) is not int or format_version != 1):
            raise ValueError(f"Collection {raw.name!r} has an unsupported memory format.")
        if format_version == 1 and memory_owner is None:
            raise ValueError("Explicitly assign memory to a user or the local CLI namespace.")
        memory = format_version == 1
        collection_id = repository.collection("memory" if memory else "rag", target, model)
        if len({record.id for record in raw.records}) != len(raw.records):
            raise ValueError(f"Duplicate source record IDs in {raw.name!r}.")
        groups: dict[tuple[str, ...], list[dict]] = {}
        dimensions: set[int] = set()
        scope: tuple[str, ...]
        for record in raw.records:
            vector = validate_embedding(record.embedding)
            dimensions.add(len(vector))
            if memory:
                assert memory_owner is not None
                row = _memory_row(collection_id, memory_owner, record, vector)
                scope = (memory_owner, row["session"], row["agent"])
            else:
                row = _document_row(collection_id, record, vector)
                scope = ()
            groups.setdefault(scope, []).append(row)
        if len(dimensions) > 1:
            raise ValueError(f"Mixed vector dimensions in {raw.name!r}.")
        for scope in sorted(groups):
            repository.lock(collection_id, *scope)
        if dimensions:
            repository.check_dimension(collection_id, dimensions.pop(), initialize=True)

        counts: Counter[str] = Counter(imported=0, unchanged=0, extra=0, probes=0)
        table = cast(Table, AgentMemoryEmbedding.__table__ if memory else DocumentEmbedding.__table__)
        for scope, payload in groups.items():
            identity = {
                "collection_id": collection_id,
                **dict(zip(("owner", "session", "agent"), scope)),
            }
            predicates = [table.c[key] == value for key, value in identity.items()]
            statement = select(table).where(*predicates)
            existing = {row["id"]: row for row in session.execute(statement).mappings()}
            missing = []
            for row in payload:
                current = existing.get(row["id"])
                if current is None:
                    missing.append(row)
                elif not _matches(current, row):
                    raise ValueError(
                        f"Existing PostgreSQL record conflicts with export in {raw.name!r}."
                    )
            if missing:
                session.execute(table.insert(), missing)
            stored = {row["id"]: row for row in session.execute(statement).mappings()}
            if any(row["id"] not in stored or not _matches(stored[row["id"]], row) for row in payload):
                raise ValueError(f"PostgreSQL record verification failed for {raw.name!r}.")
            counts.update(
                imported=len(missing),
                unchanged=len(payload) - len(missing),
                extra=len(stored) - len(payload),
            )
            step = max(1, len(payload) // 3)
            counts["probes"] += _verify_search(
                session, table, predicates, list(stored.values()), payload[::step][:3]
            )
        report[target] = {"source_records": len(raw.records), **counts}
    return report
