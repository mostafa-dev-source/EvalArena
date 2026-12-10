# Runs a separately bounded authenticated RAG query benchmark on the isolated stack.

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp

import httpx
from locust import between

from scripts.load_testing.authentication_manager import API, BASE_URL, prepare_sessions
from scripts.load_testing.multi_user_load import MultiUserEvalArena, measure, write_results


class RagUser(MultiUserEvalArena):
    wait_time = between(5, 10)

    def question(self):
        with self.client.post(
            f"{API}/rag/query",
            name=f"{API}/rag/query",
            timeout=45,
            catch_response=True,
            allow_redirects=False,
            json={"question": "What is EvalArena?", "top_k": 2, "min_score": 0.0},
        ) as response:
            if response.status_code != 200:
                response.failure(f"HTTP {response.status_code or 'transport error'}")
                return
            try:
                payload = response.json()
                if not (payload["status"] == "Generated" and payload["answer"] and payload["sources"]):
                    response.failure("RAG returned no grounded answer")
            except (KeyError, TypeError, ValueError):
                response.failure("Invalid RAG response")


# Reuse account management and restrict this workload to RAG queries.
RagUser.tasks = [RagUser.question]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=2)
    parser.add_argument("--duration", type=int, default=60)
    args = parser.parse_args()
    if not 1 <= args.users <= 4 or not 10 <= args.duration <= 120:
        parser.error("Use 1-4 users and a 10-120 second window for the local generator.")
    accounts = prepare_sessions(args.users, minimum_seconds=args.duration + 60)
    with httpx.Client(base_url=BASE_URL, trust_env=False) as client:
        info = (
            client.get(f"{API}/rag/info", headers=accounts[0].headers, timeout=10)
            .raise_for_status()
            .json()
        )
    if not info.get("indexed"):
        parser.error(
            "The isolated knowledge base needs an administrator-managed index before this benchmark."
        )
    result = measure(accounts, args.duration, 1, user_class=RagUser)
    destination = Path(mkdtemp(prefix="rag-", dir="reports/scalability"))
    write_results(destination, result)
    print(json.dumps(result["total"]), destination)
    raise SystemExit(not result["total"]["requests"] or bool(result["total"]["failures"]))
