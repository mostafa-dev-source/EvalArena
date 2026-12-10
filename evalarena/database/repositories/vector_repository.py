# Provides shared collection validation and exact cosine operations for vector stores.

import math
from collections.abc import Iterable
from ctypes import c_float
from typing import Literal
from uuid import UUID

from pgvector.sqlalchemy import Vector
from sqlalchemy import func, literal, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session
from sqlalchemy.sql.elements import ColumnElement

from evalarena.database.models.vector_store import VectorCollection

Purpose = Literal["rag", "memory"]


def validate_embedding(values: Iterable[float]) -> list[float]:
    # pgvector stores float32. Validate the values that PostgreSQL will receive.
    try:
        vector = [c_float(value).value for value in values]
    except (TypeError, OverflowError) as error:
        raise ValueError("Invalid embedding values.") from error
    if not 1 <= len(vector) <= 16000 or not all(map(math.isfinite, vector)) or not any(vector):
        raise ValueError("Invalid embedding values or dimensions. Zero embeddings are invalid.")
    return vector


def similarity(column, embedding: list[float]) -> ColumnElement[float]:
    distance = column.cosine_distance(literal(embedding, type_=Vector()))
    return func.greatest(-1.0, func.least(1.0, 1.0 - distance))


class VectorRepository:
    def __init__(self, session: Session):
        self.session = session

    def collection(self, purpose: Purpose, name: str, model: str) -> UUID:
        if not name.strip() or not model.strip():
            raise ValueError("Collection name and embedding model are required.")
        table = VectorCollection
        self.session.execute(
            insert(table)
            .values(purpose=purpose, name=name, embedding_model=model)
            .on_conflict_do_nothing(index_elements=[table.purpose, table.name])
        )
        collection = self.session.execute(
            select(table.id, table.embedding_model).where(table.purpose == purpose, table.name == name)
        ).one()
        if collection.embedding_model != model:
            raise ValueError("Collection embedding model mismatch.")
        return collection.id

    def check_dimension(self, collection_id: UUID, dimension: int, *, initialize: bool = False) -> None:
        table = VectorCollection
        if initialize:
            # A competing first writer can initialize the dimension only once.
            self.session.execute(
                update(table)
                .where(table.id == collection_id, table.dimension.is_(None))
                .values(dimension=dimension)
            )
        expected = self.session.execute(
            select(table.dimension).where(table.id == collection_id)
        ).scalar_one()
        if expected is not None and expected != dimension:
            raise ValueError("Collection embedding dimension mismatch.")

    def lock(self, collection_id: UUID, *scope: str) -> None:
        key = "/".join((str(collection_id), *scope))
        self.session.execute(select(func.pg_advisory_xact_lock(func.hashtextextended(key, 0))))
