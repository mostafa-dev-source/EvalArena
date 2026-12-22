# Configures the Celery application and background workers.

from celery import Celery
from celery.signals import worker_process_init

from evalarena.database.connection import get_engine
from evalarena.jobs.config import get_job_settings

settings = get_job_settings()


celery_app = Celery(
    "evalarena",
    broker=settings.redis_broker_url,
    backend=settings.redis_result_backend,
    include=[
        "evalarena.jobs.tasks.health_tasks",
        "evalarena.jobs.tasks.training_tasks",
        "evalarena.verity.tasks",
    ],
)


@worker_process_init.connect
def reset_inherited_pool(**_kwargs: object) -> None:
    if get_engine.cache_info().currsize:
        # Keep the parent's connections untouched and use a new pool in this child.
        get_engine().dispose(close=False)


celery_app.conf.update(
    # Use JSON instead of unsafe pickle serialization.
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    timezone="UTC",
    enable_utc=True,
    # Track when workers start executing tasks.
    task_track_started=True,
    worker_concurrency=settings.worker_concurrency,
    worker_prefetch_multiplier=1,
    task_time_limit=settings.task_time_limit,
    task_soft_time_limit=settings.task_soft_time_limit,
    result_expires=settings.result_expiration_seconds,
    broker_connection_retry_on_startup=True,
    task_publish_retry=False,
    broker_transport_options={
        "queue_order_strategy": "priority",
        "priority_steps": list(range(10)),
        "sep": ":",
        "socket_connect_timeout": 3,
        "socket_timeout": 3,
    },
    redis_socket_connect_timeout=3,
    redis_socket_timeout=3,
    result_backend_transport_options={"retry_policy": {"max_retries": 0}},
    task_default_queue="evalarena.default",
    task_default_priority=5,
)
