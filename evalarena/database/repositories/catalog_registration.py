# Registers catalog records without racing concurrent writers.

from typing import TypeVar

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from evalarena.database.base import Base

CatalogRecord = TypeVar("CatalogRecord", bound=Base)


def register_catalog_record(
    session: Session, record_type: type[CatalogRecord], unique_fields: tuple[str, ...], **values,
) -> CatalogRecord:
    statement = insert(record_type).values(**values).on_conflict_do_nothing(index_elements=unique_fields)
    session.execute(statement)
    identity = [getattr(record_type, name) == values[name] for name in unique_fields]
    return session.scalars(select(record_type).where(*identity)).one()
