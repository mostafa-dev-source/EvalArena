# Provides reusable database operations for all repositories.

from typing import Generic, TypeVar
from uuid import UUID

from sqlalchemy import select, func
from sqlalchemy.orm import Session

from evalarena.database.base import Base


ModelType = TypeVar("ModelType", bound=Base)


class BaseRepository(Generic[ModelType]):

    def __init__(
        self,
        session: Session,
        model: type[ModelType],
    ):

        self.session = session
        self.model = model

    def create(self, **data) -> ModelType:

        # Create a new database record.
        record = self.model(**data)

        self.session.add(record)
        self.session.flush()
        self.session.refresh(record)

        return record

    def get_by_id(self, record_id: UUID) -> ModelType | None:

        # Retrieve a record using its primary key.
        return self.session.get(self.model, record_id)

    def get_all(
        self,
        offset: int = 0,
        limit: int = 100,
    ) -> list[ModelType]:

        # Prevent invalid or excessively large queries.
        if offset < 0:
            raise ValueError("Offset cannot be negative")

        if not 1 <= limit <= 1000:
            raise ValueError("Limit must be between 1 and 1000")

        statement = (
            select(self.model)
            .order_by(
                self.model.created_at.desc(),
                self.model.id.desc(),
            )
            .offset(offset)
            .limit(limit)
        )

        return list(
            self.session.scalars(statement).all()
        )

    def count(self) -> int:

        # Count records without loading them into Python.
        statement = (
            select(func.count())
            .select_from(self.model)
        )

        return self.session.scalar(statement) or 0

    def exists(self, record_id: UUID) -> bool:

        return self.get_by_id(record_id) is not None