"""A single fenced inference slot shared across ModelVerity workers."""

import logging
import time
from uuid import UUID

from celery.signals import worker_ready

from evalarena.api.security_context import worker_owner
from evalarena.jobs.celery_app import celery_app

from .store import DUE, PREFIX, Store, database

log = logging.getLogger(__name__)


def schedule(worker=False):
    # A lost worker, broker publish or API process cannot orphan due work.
    try:
        db = database()
        if worker:
            db.set(PREFIX + "worker", "1", ex=20)
        if db.zcount(DUE, 0, time.time()) and db.set(PREFIX + "wake", "1", nx=True, ex=5):
            execute.delay()
    except Exception as error:
        log.warning("Evaluation scheduler unavailable", extra={"error_type": type(error).__name__})


@worker_ready.connect
def recover(sender, **kwargs):
    sender.controller.timer.call_repeatedly(5, worker_tick)
    worker_tick()


def worker_tick():
    schedule(worker=True)


@celery_app.task(name="evalarena.verity.step", ignore_result=True, soft_time_limit=80, time_limit=95)
def execute():
    db = database()
    slot = db.lock(PREFIX + "inference", timeout=110)
    if not slot.acquire(blocking=False):
        return
    try:
        pending = db.zrangebyscore(DUE, 0, time.time(), start=0, num=1)
        if not pending:
            return
        owner, uid = pending[0].decode().split(":")
        with worker_owner(UUID(owner)):
            try:
                Store(owner, db).process(uid)
            except LookupError:
                db.zrem(DUE, pending[0])
    finally:
        slot.release()
    db.delete(PREFIX + "wake")
    schedule()
