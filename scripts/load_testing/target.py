# Restricts benchmark traffic to the prepared lab or an explicitly selected disposable replica.

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class LoadTarget:
    database: str
    database_port: str
    database_user: str
    redis_port: int
    api_ports: tuple[int, ...]

    @property
    def urls(self) -> tuple[str, ...]:
        return tuple(f"http://127.0.0.1:{port}" for port in self.api_ports)

    def api_url(self, url: str | None = None) -> str:
        value = url if url is not None else self.urls[0]
        if value not in self.urls:
            raise ValueError("Use the loopback API listener configured for this load-test profile.")
        return value

    def validate_database_settings(self) -> None:
        expected = dict(
            DB_HOST="127.0.0.1",
            DB_PORT=self.database_port,
            DB_NAME=self.database,
            DB_USER=self.database_user,
        )
        if any(os.environ.get(name) != value for name, value in expected.items()):
            raise RuntimeError("Unsafe database configuration")


def load_target() -> LoadTarget:
    profile = os.getenv("EVALARENA_LOAD_PROFILE", "prepared")
    if profile == "prepared":
        return LoadTarget("evalarena_load_test", "5434", "evalarena_load_user", 6380, (8001,))
    if profile == "replica":
        return LoadTarget(
            "evalarena_069_replica_test", "55463", "evalarena_069_replica", 56463, (18001, 18000)
        )
    raise ValueError("Use the prepared or replica load-test profile.")
