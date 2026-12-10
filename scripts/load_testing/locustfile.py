# Simulate multiple users interacting with the EvalArena API.

from locust import HttpUser, between, task


class EvalArenaUser(HttpUser):
    # Wait between 1 and 3 seconds between tasks.
    wait_time = between(1, 3)

    @task
    def check_health(self):
        # Check whether the EvalArena API is running.
        self.client.get("/health")
