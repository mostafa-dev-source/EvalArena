import json

import pytest

from evalarena.agents.memory import (
    AgentMemory, PgVectorMemory, MemoryAgent, MemoryPolicy, Scope, estimate_tokens, evaluate_memory,
)
from evalarena.experiments.experiment_tracker import save_experiment


def fake_embeddings(texts):
    return [[2.0 if "iris" in text.lower() else 0.1,
             2.0 if "latency" in text.lower() else 0.1] for text in texts]


@pytest.fixture
def store(vector_collection):
    return PgVectorMemory(fake_embeddings, model="test", collection=vector_collection)


def test_scoped_retrieval_persistence_dedup_and_filters(store, vector_collection):
    scope = Scope(session="first")
    memory = AgentMemory(scope, store)
    expected = memory.remember("experiment", "Iris accuracy 0.95", tags={"dataset": "Iris"})
    assert memory.remember("experiment", "Iris  accuracy 0.95", tags={"dataset": "Iris"}) == expected
    memory.remember("experiment", "Latency 20 ms", tags={"dataset": "Other"})
    for foreign in [Scope(session="second"), Scope(session="first", agent="reviewer")]:
        AgentMemory(foreign, store).remember("experiment", "Iris private")
    reopened = PgVectorMemory(fake_embeddings, model="test", collection=vector_collection)
    actual = AgentMemory(scope, reopened)
    assert len(reopened.records(scope)) == 2
    assert [hit.record.id for hit in actual.retrieve("Iris", tags={"dataset": "Iris"})] == [expected]
    assert evaluate_memory(actual, {"Iris": [expected]}, k=1)["recall_at_k"] == 1
    with pytest.raises(ValueError, match="model mismatch"):
        PgVectorMemory(fake_embeddings, model="other", collection=vector_collection)


def test_expiration_and_importance_retention(vector_collection):
    now = [1000.0]
    store = PgVectorMemory(fake_embeddings, model="test", collection=vector_collection, clock=lambda: now[0])
    scope = Scope(session="retention")
    memory = AgentMemory(scope, store, MemoryPolicy(ttl_seconds=10, max_records=1))
    keep = memory.remember("weakness", "Iris gap")
    memory.remember("semantic", "Latency ordinary")
    assert [record.id for record in store.records(scope)] == [keep]
    now[0] += 10
    assert memory.retrieve("Iris") == []
    memory.remember("semantic", "Latency updated")
    assert len(store.records(scope)) == 1


def test_summary_context_budget_and_snapshot(store, vector_collection):
    scope = Scope(session="snapshot")
    policy = MemoryPolicy(context_tokens=260, working_items=1)
    memory = AgentMemory(scope, store, policy)
    memory.add_turn("user", "Iris experiment")
    memory.add_turn("assistant", "I found the Iris results.")
    memory.set_working("task", {"stage": "review"})
    with pytest.raises(ValueError, match="full"):
        memory.set_working("other", 1)
    summary = memory.summarize(lambda prompt: "Iris results were retrieved.", keep_recent=1)
    memory.remember("semantic", "Iris " * 200)
    clone_store = PgVectorMemory(fake_embeddings, model="test", collection=f"{vector_collection}_snapshot")
    clone = AgentMemory(scope, clone_store, policy)
    clone.restore(memory.snapshot())
    assert json.loads(clone.snapshot())["working"] == {"task": {"stage": "review"}}
    assert [turn.content for turn in clone.turns] == ["I found the Iris results."]
    context = clone.context("Iris")
    assert estimate_tokens(json.dumps(context, ensure_ascii=False)) <= 260
    assert summary in {item.get("id") for item in context}
    with pytest.raises(ValueError, match="scope"):
        AgentMemory(Scope(session="foreign"), clone_store).restore(memory.snapshot())


def test_agent_uses_tracked_experiments_as_untrusted_evidence(store, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    save_experiment("Tree", "Iris", 0.91, {})
    memory = AgentMemory(Scope(session="agent"), store)
    expected, = memory.ingest_experiments()
    prompts = []

    def llm(prompt):
        prompts.append(prompt)
        return '{"action":"finish","answer":"Tree measured 0.91."}'

    result = MemoryAgent(llm, memory=memory).run("Find my Iris experiment")
    assert result["memory_ids"] == [expected]
    assert "Untrusted memory data" in prompts[0]
    assert "0.91" in prompts[0]
    assert {record.kind for record in store.records(memory.scope)} == {"episode", "experiment"}


def test_agent_degrades_when_embedding_is_unavailable(store, monkeypatch):
    memory = AgentMemory(Scope(session="agent"), store)
    memory.remember("semantic", "Iris")

    def unavailable(texts):
        raise ConnectionError("offline")

    monkeypatch.setattr(store, "embed", unavailable)
    result = MemoryAgent(lambda _: '{"action":"finish","answer":"No evidence"}', memory=memory).run("Iris")
    assert result["status"] == "completed"
    assert result["memory_ids"] == []
