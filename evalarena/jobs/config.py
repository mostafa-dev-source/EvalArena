# Defines configuration settings for background job processing.

from functools import lru_cache

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class JobSettings(BaseSettings):
    redis_broker_url: str = "redis://127.0.0.1:6379/0"

    redis_result_backend: str = "redis://127.0.0.1:6379/1"

    worker_concurrency: int = Field(default=1, ge=1, le=8)

    task_time_limit: int = Field(default=3600, ge=60)

    task_soft_time_limit: int = Field(default=3300, ge=30)

    result_expiration_seconds: int = 86400
    heartbeat_interval_seconds: int = Field(default=10, ge=1, le=60)
    stale_after_seconds: int = Field(default=120, ge=5, le=900)
    dispatch_poll_seconds: float = Field(default=1, gt=0, le=30)
    dispatch_recheck_seconds: int = Field(default=300, ge=10, le=3600)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        hide_input_in_errors=True,
    )

    @model_validator(mode="after")
    def validate_intervals(self):
        if self.stale_after_seconds <= self.heartbeat_interval_seconds * 2:
            raise ValueError("Stale timeout must exceed twice the heartbeat interval")
        if self.task_soft_time_limit >= self.task_time_limit:
            raise ValueError("Soft time limit must be shorter than the hard limit")
        return self


@lru_cache(maxsize=1)
def get_job_settings() -> JobSettings:

    return JobSettings()
