"""Redis AOF-backed state. Only tenant IDs and job IDs cross the Celery broker."""

import json
import time
from uuid import UUID, uuid4

from . import engine

PREFIX = "mv:v1:"
DUE = PREFIX + "due"
TTL = 30 * 86400
LIMIT = 30


def database():
    from evalarena.api.access import redis_client
    from evalarena.jobs.config import get_job_settings

    return redis_client(get_job_settings().redis_result_backend)


def encode(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":"))


def authorized(owner):
    """Honor role changes and deactivation before each new unit of work."""
    from sqlalchemy import select

    from evalarena.database.connection import session_scope
    from evalarena.database.models.auth import User

    with session_scope() as session:
        return (
            session.scalar(
                select(User.id).where(
                    User.id == UUID(owner), User.active.is_(True), User.role.in_(("admin", "engineer"))
                )
            )
            is not None
        )


class Store:
    def __init__(self, owner, client=None):
        self.owner = owner
        self.db = client if client is not None else database()
        self.base = PREFIX + owner + ":"

    def guard(self):
        return self.db.lock(self.base + "lock", timeout=12, blocking_timeout=3)

    def worker_online(self):
        return bool(self.db.exists(PREFIX + "worker"))

    def get(self, kind, uid):
        data = self.db.get(self.base + kind + ":" + uid)
        if not data:
            raise LookupError("Private record not found")
        return json.loads(data)

    def items(self, kind):
        index = self.base + kind + "s"
        self.db.zremrangebyscore(index, 0, time.time() - TTL)
        ids = self.db.zrevrange(index, 0, LIMIT - 1)
        if not ids:
            return []
        values = self.db.mget([self.base + kind + ":" + uid.decode() for uid in ids])
        return [json.loads(v) for v in values if v]

    def save(self, kind, item, delay=0):
        uid = item["id"]
        index = self.base + kind + "s"
        key = self.base + kind + ":" + uid
        current = time.time()
        with self.db.pipeline() as pipe:
            pipe.set(key, encode(item), ex=TTL)
            pipe.zadd(index, {uid: current})
            pipe.expire(index, TTL)
            if kind == "run":
                member = self.owner + ":" + uid
                if item["state"] in {*engine.TERMINAL, "paused"}:
                    pipe.zrem(DUE, member)
                else:
                    pipe.zadd(DUE, {member: current + delay})
                tid = item["target"].get("id")
                if tid:
                    pipe.expire(self.base + "model:" + tid, TTL)
                    pipe.zadd(self.base + "models", {tid: current}, xx=True)
                    pipe.expire(self.base + "models", TTL)
            pipe.execute()

    def add(self, kind, item):
        with self.guard():
            existing = self.items(kind)
            if len(existing) >= (LIMIT if kind == "run" else 10):
                raise ValueError("Retention quota reached. Delete an older entry.")
            if kind == "run":
                if any(v["state"] not in engine.TERMINAL for v in existing):
                    raise ValueError("Finish or cancel your current run first.")
                if item["target"].get("id"):
                    self.get("model", item["target"]["id"])
            self.save(kind, item)

    def remove(self, kind, uid):
        with self.guard():
            item = self.get(kind, uid)
            if kind == "run" and item["state"] not in engine.TERMINAL:
                raise ValueError("Cancel this run before deletion.")
            if kind == "model" and any(
                r["target"].get("id") == uid and r["state"] not in engine.TERMINAL
                for r in self.items("run")
            ):
                raise ValueError("A run still needs this model.")
            with self.db.pipeline() as pipe:
                pipe.delete(self.base + kind + ":" + uid)
                pipe.zrem(self.base + kind + "s", uid)
                pipe.execute()

    def change(self, uid, action):
        with self.guard():
            run = self.get("run", uid)
            engine.control(run, action)
            self.save("run", run, 120 if run["state"] in {"pausing", "cancelling"} else 0)
            return run

    def process(self, uid):
        with self.guard():
            run = self.get("run", uid)
            if run["state"] in {*engine.TERMINAL, "paused"}:
                return
            if run["state"] in {"pausing", "cancelling"}:
                if run["state"] == "cancelling":
                    engine.finish(run, "cancelled", "Cancelled by owner.")
                elif run["target"]["provider"] not in ("ollama", "file", "local", "fine-tuned"):
                    engine.finish(
                        run, "failed", "Interrupted while pausing. Provider outcome uncertain."
                    )
                else:
                    run["state"] = "paused"
                run.pop("lease", None)
                self.save("run", run)
                return
            if run["state"] == "running":
                run["interruptions"] += 1
                if run["interruptions"] > 1 or run["target"]["provider"] not in (
                    "ollama",
                    "file",
                    "local",
                    "fine-tuned",
                ):
                    engine.finish(
                        run,
                        "failed",
                        "Interrupted request. Outcome uncertain, automatic replay suppressed.",
                    )
                    self.save("run", run)
                    return
                engine.event(run, "Recovered from the last completed check.")
            engine.prepare(run)
            run["state"] = "running"
            run["lease"] = uuid4().hex
            self.save("run", run, 120)
        try:
            if authorized(self.owner):
                tid = run["target"].get("id")
                private = self.get("model", tid)["private"] if tid else {}
                engine.advance(self.owner, run, private)
            else:
                engine.finish(run, "blocked", "This account no longer has permission to evaluate.")
        except Exception as error:
            engine.finish(run, "failed", "Processing failed (" + type(error).__name__ + ").")
        with self.guard():
            current = self.get("run", uid)
            if current.get("lease") != run["lease"]:
                return
            if current["state"] == "cancelling":
                run = engine.finish(current, "cancelled", "Cancelled by owner.")
            elif current["state"] == "pausing" and run["state"] not in engine.TERMINAL:
                run["state"] = "paused"
                engine.event(run, "Paused after checkpoint.")
            elif run["state"] == "running":
                run["state"] = "queued"
            run.pop("lease", None)
            self.save("run", run, {"waiting": 20, "retrying": 4}.get(run["state"], 0))
