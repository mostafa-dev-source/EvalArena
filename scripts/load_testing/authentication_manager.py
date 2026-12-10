# Prepares real API sessions and verifies account ownership before a measured run.

import base64
import json
import os
import sys
import time
from dataclasses import dataclass, field
from getpass import getpass
from uuid import UUID

import httpx

from scripts.load_testing.seed_database import EVALUATION_PROTOCOL, generate_id
from scripts.load_testing.target import load_target
from scripts.load_testing.verify_data import USER_EMAILS

BASE_URL = load_target().api_url()
LOGIN_LIMIT = 12
LOGIN_WINDOW = 60
API = "/api/v1"


@dataclass(frozen=True)
class Account:
    email: str
    user_id: str
    access_token: str = field(repr=False)
    expires: int
    dataset_version: str

    @property
    def headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.access_token}"}

    @property
    def leaderboard_params(self) -> dict[str, str | int]:
        return {
            "dataset_version_id": self.dataset_version,
            "evaluation_protocol": EVALUATION_PROTOCOL,
            "metric": "accuracy",
            "split": "test",
            "limit": 20,
        }


def _claims(token: str) -> dict:
    # Claims only inform local scheduling. The API verifies the token on every request.
    try:
        payload = token.split(".")[1]
        return json.loads(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except (IndexError, ValueError) as error:
        raise RuntimeError("The API returned an invalid access token.") from error


def response_items(payload: object) -> list[dict]:
    if not isinstance(payload, dict) or not isinstance(payload.get("items"), list):
        raise ValueError("Expected an API page with an items list.")
    if not all(isinstance(item, dict) for item in payload["items"]):
        raise ValueError("The API page contains an invalid item.")
    return payload["items"]


def _login(client: httpx.Client, email: str, password: str) -> str:
    response = client.post(f"{API}/auth/login", json={"email": email, "password": password})
    if response.status_code == 429:
        retry = response.headers.get("Retry-After", str(LOGIN_WINDOW))
        print(f"Login rate limit reached. Waiting {retry} seconds.", flush=True)
        time.sleep(max(1, min(120, int(retry))) + 0.25)
        response = client.post(f"{API}/auth/login", json={"email": email, "password": password})
    response.raise_for_status()
    return response.json()["access_token"]


def _check_account(client: httpx.Client, email: str, token: str, peer: str) -> Account:
    claims = _claims(token)
    expires = claims.get("exp")
    identifier = str(UUID(claims["sub"]))
    if type(expires) is not int or expires <= time.time():
        raise RuntimeError("The API returned an expired or invalid access token.")
    version = str(generate_id(f"distributed-{email}-dataset-0-v1"))
    account = Account(email, identifier, token, expires, version)
    headers = account.headers
    profile = client.get(f"{API}/auth/me", headers=headers).raise_for_status().json()
    if profile["id"] != identifier or profile["email"] != email or profile["role"] != "engineer":
        raise RuntimeError("The API identity does not match the requested synthetic engineer.")

    dataset = str(generate_id(f"distributed-{email}-dataset-0"))
    datasets = client.get(f"{API}/datasets", headers=headers).raise_for_status().json()
    if dataset not in {item["id"] for item in response_items(datasets)}:
        raise RuntimeError(f"The fixture dataset is missing for {email}. Run distribute_data first.")
    path = f"{API}/datasets/{dataset}/versions"
    versions = client.get(path, headers=headers).raise_for_status().json()
    if version not in {item["id"] for item in response_items(versions)}:
        raise RuntimeError(f"The fixture dataset version is missing for {email}.")

    leaderboard = (
        client.get(f"{API}/leaderboards", headers=headers, params=account.leaderboard_params)
        .raise_for_status()
        .json()
    )
    if not isinstance(leaderboard, list) or not leaderboard:
        raise RuntimeError(f"The fixture leaderboard is empty for {email}.")
    peer_dataset = generate_id(f"distributed-{peer}-dataset-0")
    peer_experiment = generate_id(f"distributed-{peer}-experiment-0")
    peer_job = generate_id(f"distributed-{peer}-job-0")
    private_paths = (
        f"datasets/{peer_dataset}/versions",
        f"experiments/{peer_experiment}",
        f"jobs/{peer_job}",
    )
    for path in private_paths:
        if client.get(f"{API}/{path}", headers=headers).status_code != 404:
            raise RuntimeError("A synthetic engineer can access another engineer's private resource.")
    return account


def prepare_sessions(user_count: int, minimum_seconds: float = 0) -> list[Account]:
    if not 1 <= user_count <= len(USER_EMAILS):
        raise ValueError("Use between 1 and 100 synthetic accounts.")
    password = os.getenv("LOAD_USER_PASSWORD")
    if password is None and sys.stdin.isatty():
        password = getpass("Synthetic load-user password: ")
    if not password:
        raise RuntimeError(
            "Set LOAD_USER_PASSWORD locally or enter it at an interactive terminal prompt."
        )

    accounts = []
    batch_started = time.monotonic()
    with httpx.Client(base_url=BASE_URL, timeout=15, trust_env=False) as client:
        client.get("/health").raise_for_status()
        for index, email in enumerate(USER_EMAILS[:user_count]):
            if index % LOGIN_LIMIT == 0:
                if index:
                    time.sleep(max(0, batch_started + LOGIN_WINDOW + 0.25 - time.monotonic()))
                batch_started = time.monotonic()
            token = _login(client, email, password)
            peer = USER_EMAILS[(index + 1) % len(USER_EMAILS)]
            accounts.append(_check_account(client, email, token, peer))
            if (index + 1) % LOGIN_LIMIT == 0 or index + 1 == user_count:
                print(f"Prepared {index + 1}/{user_count} validated sessions.", flush=True)
    if len({item.user_id for item in accounts}) != user_count:
        raise RuntimeError("Prepared sessions do not have unique API identities.")
    if min(item.expires for item in accounts) <= time.time() + minimum_seconds:
        raise RuntimeError("A prepared token will expire before the planned benchmark ends.")
    return accounts
