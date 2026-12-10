# Exercises PostgreSQL memory isolation and capacity under independent Celery processes.

import os
import sys
from collections.abc import Sequence
from time import sleep
from uuid import UUID, uuid4

import pytest
from celery.contrib.testing.worker import start_worker
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from evalarena.agents.memory import AgentMemory, MemoryPolicy, PgVectorMemory, Scope
from evalarena.api.security_context import worker_owner
from evalarena.database.connection import session_scope
from evalarena.database.models.vector_store import AgentMemoryEmbedding
from evalarena.jobs.celery_app import celery_app

pytestmark = [pytest.mark.postgresql, pytest.mark.usefixtures("vector_database")]


def encode(texts: Sequence[str]) -> list[list[float]]:
    return [[1.0, 2.0] for _ in texts]


@celery_app.task(name="evalarena.test.vector_memory_write")
def write_memory(collection: str, user: str, content: str, importance: float) -> tuple[int, str]:
    def slow_embed(texts: Sequence[str]) -> list[list[float]]:
        sleep(0.15)
        return encode(texts)

    with worker_owner(UUID(user)):
        store = PgVectorMemory(slow_embed, model="worker-fixture", collection=collection)
        memory = AgentMemory(Scope(session="shared-session"), store, MemoryPolicy(max_records=3))
        return os.getpid(), memory.remember("semantic", content, importance=importance)


@pytest.mark.celery_redis
@pytest.mark.skipif(
    sys.platform != "linux" or os.getenv("EVALARENA_PREFORK_TESTS") != "1",
    reason="Requires isolated Redis and Linux Celery prefork children",
)
def test_celery_prefork_serializes_writes_and_does_not_share_owners(vector_collection):
    owner, other = uuid4(), uuid4()
    store = PgVectorMemory(encode, model="worker-fixture", collection=vector_collection)
    queue = f"vector.test.{uuid4().hex}"
    jobs = [
        (owner, "shared record", 1.0),
        (owner, "shared record", 1.0),
        (owner, "second", 0.9),
        (owner, "third", 0.8),
        (owner, "evict", 0.2),
        (other, "shared record", 1.0),
        (other, "other user's record", 0.9),
    ]
    with start_worker(
        celery_app, pool="prefork", concurrency=2, queues=[queue], perform_ping_check=False
    ):
        tasks = [
            write_memory.apply_async(
                args=(vector_collection, str(user), content, importance), queue=queue
            )
            for user, content, importance in jobs
        ]
        results = [task.get(timeout=45) for task in tasks]
    assert len({pid for pid, _ in results}) == 2
    assert results[0][1] == results[1][1] == results[5][1]
    scope = Scope(session="shared-session")
    assert store.records(scope) == []
    with worker_owner(owner):
        assert {record.text for record in store.records(scope)} == {"shared record", "second", "third"}
        assert len(store.search(scope, "query", k=3, weight=0.5)) == 3
    with worker_owner(other):
        assert {record.text for record in store.records(scope)} == {
            "shared record",
            "other user's record",
        }
        assert not store.records(Scope(session="shared-session", agent="manager"))


def test_failed_memory_batch_rolls_back_expiry_and_database_constraints(vector_collection, monkeypatch):
    now = [1000.0]
    store = PgVectorMemory(
        encode, model="worker-fixture", collection=vector_collection, clock=lambda: now[0]
    )
    scope = Scope(session="rollback")
    memory = AgentMemory(scope, store, MemoryPolicy(ttl_seconds=10))
    expired = memory.remember("semantic", "Temporary")
    now[0] += 11
    monkeypatch.setattr(store, "embed", lambda texts: [[1.0] for _ in texts])
    with pytest.raises(ValueError, match="dimension mismatch"):
        memory.remember("semantic", "Incompatible new record")
    table = AgentMemoryEmbedding
    statement = select(table).where(table.collection_id == store.collection_id)
    with session_scope() as session:
        row = session.scalars(statement).one()
        assert row.id == expired
        with pytest.raises(IntegrityError):
            with session.begin_nested():
                row.embedding = [0.0, 0.0]
                session.flush()
        with pytest.raises(IntegrityError):
            with session.begin_nested():
                row.embedding = [1.0]
                session.flush()
        assert session.scalars(statement).one().embedding == pytest.approx([0.4472136, 0.8944272])
    assert store.records(scope) == []
    monkeypatch.setattr(store, "embed", encode)
    assert memory.remember("semantic", "Temporary") == expired
    assert len(store.records(scope)) == 1
