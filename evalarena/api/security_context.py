# Carries authenticated ownership across API calls and background execution.

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import or_


@dataclass(frozen=True)
class Principal:
    id: UUID
    role: str
    via_key: bool = False


principal_context: ContextVar[Principal | None] = ContextVar("principal", default=None)


def owner_id() -> UUID | None:
    principal = principal_context.get()
    return principal.id if principal else None


def visible_to_principal(statement, model, *, shared: bool = False):
    principal = principal_context.get()
    if principal is None or principal.role == "admin":
        return statement
    predicate = model.owner_id == principal.id
    if shared:
        predicate = or_(predicate, model.owner_id.is_(None))
    return statement.where(predicate)


def can_read(record, *, shared: bool = False) -> bool:
    if record is None:
        return False
    principal = principal_context.get()
    return (
        principal is None
        or principal.role == "admin"
        or record.owner_id == principal.id
        or (shared and record.owner_id is None)
    )


@contextmanager
def worker_owner(identifier: UUID | None) -> Iterator[None]:
    token = principal_context.set(Principal(identifier, "engineer") if identifier else None)
    try:
        yield
    finally:
        principal_context.reset(token)
