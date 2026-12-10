# Simulate authenticated users interacting with EvalArena.

import os

from locust import HttpUser, between, task
from locust.exception import StopUser


class AuthenticatedEvalArenaUser(HttpUser):
    wait_time = between(1, 3)

    def on_start(self):
        # Authenticate when a simulated user starts.
        response = self.client.post(
            "/api/v1/auth/login",
            json={
                "email": os.environ["LOAD_TEST_EMAIL"],
                "password": os.environ["LOAD_TEST_PASSWORD"],
            },
        )

        if response.status_code != 200:
            raise StopUser()

        access_token = response.json().get("access_token")

        if not access_token:
            raise StopUser()

        # Include the access token in subsequent requests.
        self.client.headers.update({"Authorization": f"Bearer {access_token}"})

    @task(3)
    def get_models(self):
        self.client.get("/api/v1/models/catalog")

    @task(3)
    def get_experiments(self):
        self.client.get("/api/v1/experiments")

    @task(2)
    def get_datasets(self):
        self.client.get("/api/v1/datasets")

    @task(2)
    def get_jobs(self):
        self.client.get("/api/v1/jobs")

    @task(1)
    @task(1)
    def get_leaderboards(self):
        # Retrieve rankings for the synthetic benchmark dataset.
        self.client.get(
            "/api/v1/leaderboards",
            params={
                "dataset_version_id": ("99a121d4-f1ee-5200-a4b6-559663b727c1"),
                "evaluation_protocol": "synthetic-load-test-v1",
                "metric": "accuracy",
                "split": "test",
                "limit": 20,
            },
            name="/api/v1/leaderboards",
        )

    @task(1)
    def get_current_user(self):
        self.client.get("/api/v1/auth/me")
