# Submits and verifies a real training job through the container frontend proxy.

import argparse
import os
import time

import httpx


def verify_vectors(mode: str) -> None:
    """Exercise real database operations with a deterministic CPU encoder in the stack."""
    from importlib.util import find_spec

    import torch

    from evalarena.agents.memory import AgentMemory, PgVectorMemory, Scope
    from evalarena.rag.pgvector_retriever import PgVectorRetriever

    class Encoder:
        model_name = "compose-smoke-vector-v1"

        def is_loaded(self):
            return True

        def encode(self, texts):
            return torch.tensor([[1.0, 0.0] if "Iris" in text else [0.0, 1.0] for text in texts])

    assert find_spec("chromadb") is None, "Legacy Chroma dependency is installed in the image"
    encoder = Encoder()
    retriever = PgVectorRetriever("compose-smoke-rag", encoder=encoder)
    store = PgVectorMemory(lambda texts: encoder.encode(texts).tolist(), model=encoder.model_name,
                           collection="compose-smoke-memory")
    memory = AgentMemory(Scope(session="compose-smoke", agent="reviewer"), store)
    if mode == "seed":
        retriever.index([
            {"id": "iris-1", "source": "training.txt", "text": "Iris training"},
            {"id": "log-1", "source": "other.txt", "text": "Unrelated evidence"},
        ])
        memory.remember("experiment", "Iris training job", tags={"dataset": "Iris"})
    result, = retriever.retrieve("Iris", top_k=1)
    assert result["id"] == "iris-1" and result["score"] >= 0.999
    recalled, = memory.retrieve("Iris", tags={"dataset": "Iris"})
    assert recalled.record.text == "Iris training job" and recalled.similarity >= 0.999
    assert not store.records(Scope(session="compose-smoke", agent="other"))
    print(f"PostgreSQL vectors verified ({mode}).")


def verify(base_url: str, email: str, password: str, existing: str | None) -> str:
    with httpx.Client(base_url=base_url, timeout=10) as client:
        assert client.get("/").status_code == 200
        assert client.get("/health").json()["status"] == "healthy"
        auth = client.post("/api/v1/auth/login", json={"email": email, "password": password})
        auth.raise_for_status()
        client.headers["Authorization"] = f"Bearer {auth.json()['access_token']}"
        if existing:
            job_id = existing
        else:
            request = client.post("/api/v1/jobs", json={
                "job_type": "neural_training", "configuration": {"epochs": 3},
            })
            request.raise_for_status()
            job_id = request.json()["id"]
        path = f"/api/v1/jobs/{job_id}"
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            response = client.get(path)
            response.raise_for_status()
            job = response.json()
            if job["status"] == "completed":
                assert job["progress"] == 100 and job["experiment_id"]
                result = client.get(f"{path}/result")
                result.raise_for_status()
                assert result.json()["result"]["epochs_trained"] == 3
                experiment = client.get(f"/api/v1/experiments/{job['experiment_id']}/metrics")
                experiment.raise_for_status()
                assert any(row["name"] == "accuracy" for row in experiment.json()["items"])
                return job_id
            if job["status"] in ("cancelled", "failed"):
                raise RuntimeError(f"Training smoke job ended as {job['status']}")
            time.sleep(2)
    raise TimeoutError("Training smoke job did not finish")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify the running EvalArena stack")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--job-id")
    parser.add_argument("--vectors", choices=["seed", "verify"])
    args = parser.parse_args()
    if args.vectors:
        verify_vectors(args.vectors)
    else:
        print(verify(args.base_url, os.environ["SMOKE_EMAIL"], os.environ["SMOKE_PASSWORD"], args.job_id))
