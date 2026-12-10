# Submits and verifies a real training job through the container frontend proxy.

import argparse
import os
import time

import httpx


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
    args = parser.parse_args()
    print(verify(args.base_url, os.environ["SMOKE_EMAIL"], os.environ["SMOKE_PASSWORD"], args.job_id))
