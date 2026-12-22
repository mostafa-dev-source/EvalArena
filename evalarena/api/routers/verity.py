"""Single-entry workflow API. All reads and controls are namespaced to the authenticated owner."""

from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Body, Depends, HTTPException, Query, Response
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator
from redis.exceptions import RedisError

from evalarena.api import security
from evalarena.api.security_context import principal_context
from evalarena.database.connection import session_scope
from evalarena.verity import BRAND, VERSION, artifacts, benchmarks, engine, providers, reports
from evalarena.verity.resources import resources
from evalarena.verity.store import Store
from evalarena.verity.tasks import schedule


def tenant(response: Response):
    principal = principal_context.get()
    if not principal:
        raise HTTPException(401, "Sign in required")
    response.headers["Cache-Control"] = "private, no-store"
    try:
        yield Store(str(principal.id))
    except LookupError:
        raise HTTPException(404, "Record unavailable") from None
    except RedisError:
        raise HTTPException(503, "Workflow storage unavailable") from None
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from None


Owner = Annotated[Store, Depends(tenant)]
router = APIRouter(prefix="/api/v1/verity", tags=["Autonomous evaluations"])


def audit(store, action, uid):
    with session_scope() as session:
        security.audit(session, "verity." + action, UUID(store.owner), UUID(uid))


class Input(BaseModel):
    model_config = ConfigDict(
        extra="forbid", hide_input_in_errors=True, str_strip_whitespace=True, allow_inf_nan=False
    )


class Connection(Input):
    provider: str = Field(pattern=r"^[a-z][a-z0-9_-]{1,31}$")
    model: str = Field(max_length=120, pattern=r"^[a-zA-Z0-9][a-zA-Z0-9:/._-]*$")
    key: SecretStr | None = Field(default=None, max_length=2048)


class Evaluation(Input):
    provider: str = Field(min_length=1, max_length=40)
    model: str = Field(min_length=1, max_length=255)
    profile: Literal["quick", "standard", "deep", "custom"] = "standard"
    use_case: str = Field(default="", max_length=240)
    tests: list[str] = Field(default_factory=list, max_length=24)

    @model_validator(mode="after")
    def valid_tests(self):
        permitted = set(benchmarks.NAMES) - set(benchmarks.EXCLUSIONS)
        if set(self.tests) - permitted or (self.profile == "custom" and not self.tests):
            raise ValueError("Choose supported tests for the custom profile")
        return self


class Retest(Input):
    action: Literal["repeat", "apply"]
    approved: Literal[True]

    @model_validator(mode="before")
    @classmethod
    def explicit_approval(cls, data):
        if not isinstance(data, dict) or data.get("approved") is not True:
            raise ValueError("Explicit approval is required")
        return data


def public(run):
    return {**{k: v for k, v in run.items() if k != "lease"}, "proposal": reports.proposal(run)}


@router.get("/catalog")
def catalog(store: Owner):
    try:
        enabled = providers.vault() is not None
    except (ImportError, ValueError):
        enabled = False
    options = [
        {
            "id": key,
            "label": v[0],
            "needs_key": key in providers.CLOUD,
            "accepts_key": key not in providers.ADAPTERS,
        }
        for key, v in {**providers.endpoints(), **providers.ADAPTERS}.items()
        if enabled or key not in providers.CLOUD
    ]
    return {
        "brand": BRAND,
        "version": VERSION,
        "targets": providers.installed(store.owner) + [m["target"] for m in store.items("model")],
        "providers": options,
        "vault": enabled,
        "tests": {k: v for k, v in benchmarks.NAMES.items() if k not in benchmarks.EXCLUSIONS},
        "resources": resources(),
        "upload_limit": artifacts.MAX_FILE,
    }


@router.post("/models", status_code=201)
def connect(body: Connection, store: Owner):
    if body.provider not in {*providers.endpoints(), *providers.ADAPTERS}:
        raise HTTPException(422, "Select an enabled provider")
    key = body.key.get_secret_value() if body.key else ""
    if body.provider in providers.CLOUD and not key:
        raise HTTPException(422, "A provider key is required")
    if body.provider in providers.ADAPTERS and key:
        raise HTTPException(422, "This extension does not accept a key")
    uid = uuid4().hex
    try:
        private = {"cipher": providers.seal(store.owner, uid, key)} if key else {}
    except (ImportError, ValueError):
        raise HTTPException(503, "Provider vault unavailable") from None
    if body.provider not in providers.ADAPTERS:
        private["destination"] = providers.destination(body.provider)
    target = {"provider": body.provider, "id": uid, "model": body.model}
    store.add("model", {"id": uid, "private": private, "target": target})
    audit(store, "register", uid)
    return target


@router.post("/uploads/{upload_id}")
def upload(
    upload_id: UUID,
    store: Owner,
    offset: Annotated[int, Query(ge=0, le=artifacts.MAX_FILE)],
    name: Annotated[str, Query(max_length=100, pattern=r"^[\w .-]+$")],
    data: Annotated[bytes, Body(media_type="application/octet-stream")],
    final: bool = False,
):
    """One ephemeral upload per owner. Raw chunks expire in five minutes. No filesystem paths."""
    if not data or len(data) > 120 * 1024 or offset + len(data) > artifacts.MAX_FILE:
        raise HTTPException(413, "Chunk or file limit exceeded")
    key = store.base + "upload"
    with store.guard():
        if offset == 0:
            with store.db.pipeline() as pipe:
                pipe.set(key + ":ref", upload_id.hex, ex=300)
                pipe.set(key, data, ex=300)
                pipe.execute()
        else:
            if store.db.get(key + ":ref") != upload_id.hex.encode() or store.db.strlen(key) != offset:
                raise HTTPException(409, "Expired or out-of-order upload")
            with store.db.pipeline() as pipe:
                pipe.append(key, data)
                pipe.expire(key, 300)
                pipe.expire(key + ":ref", 300)
                pipe.execute()
        if not final:
            return {"offset": offset + len(data)}
        raw = store.db.getdel(key)
        store.db.delete(key + ":ref")
    try:
        meta, private = artifacts.inspect_file(name, raw or b"")
    except ValueError:
        raise HTTPException(422, artifacts.INVALID) from None
    uid = uuid4().hex
    target = {"id": uid, "provider": "file", "model": name, **meta}
    store.add("model", {"id": uid, "target": target, "private": private or {}})
    audit(store, "upload", uid)
    return target


@router.delete("/models/{uid}", status_code=204)
def delete_model(uid: UUID, store: Owner):
    store.remove("model", uid.hex)
    audit(store, "delete_model", uid.hex)


@router.get("/runs")
def history(store: Owner):
    return [
        {
            "id": r["id"],
            "model": r["target"]["model"],
            "state": r["state"],
            "created": r["created"],
            "profile": r["config"]["profile"],
            "score": r.get("summary", {}).get("score"),
        }
        for r in store.items("run")
    ]


def submit(store, target, config, parent=None):
    run = engine.create(target, config, parent)
    if not any(r["state"] == "pending" for r in run["checks"]) and target.get("provider") != "file":
        raise HTTPException(422, "No applicable test selected")
    store.add("run", run)
    audit(store, "retest" if parent else "start", run["id"])
    schedule()
    return public(run)


def resolve(body: Evaluation, store: Store):
    if body.provider == "registered":
        target = store.get("model", UUID(body.model).hex)["target"]
    else:
        target = next(
            (
                m
                for m in providers.installed(store.owner)
                if m["provider"] == body.provider and m["model"] == body.model
            ),
            None,
        )
        if not target:
            raise HTTPException(422, "No matching installed model")
    config = {
        "profile": body.profile,
        "tests": body.tests,
        "use_case": body.use_case,
        "max_tokens": 32,
        "prefix": "",
    }
    return target, config


@router.post("/estimate")
def estimate(body: Evaluation, store: Owner):
    target, config = resolve(body, store)
    return engine.budget(target, config, benchmarks.plan(target, config))


@router.post("/runs", status_code=202)
def start(body: Evaluation, store: Owner):
    return submit(store, *resolve(body, store))


@router.get("/runs/{uid}")
def read(uid: UUID, store: Owner):
    return {**public(store.get("run", uid.hex)), "worker_online": store.worker_online()}


@router.post("/runs/{uid}/control/{action}")
def change(uid: UUID, action: Literal["pause", "resume", "cancel"], store: Owner):
    run = store.change(uid.hex, action)
    audit(store, action, uid.hex)
    if action == "resume":
        schedule()
    return public(run)


@router.post("/runs/{uid}/retest", status_code=202)
def retest(uid: UUID, body: Retest, store: Owner):
    run = store.get("run", uid.hex)
    if run["state"] not in engine.TERMINAL or run["version"] != VERSION:
        raise HTTPException(409, "A finished run on the same benchmark version is required")
    old = run["config"]
    cfg = dict(old)
    if body.action == "apply":
        proposed = reports.proposal(run)
        if not proposed:
            raise HTTPException(409, "No setting change proposed")
        cfg.update(proposed["settings"])
    parent = {
        "id": uid.hex,
        "settings": {key: old[key] for key in ("prefix", "max_tokens")},
        "score": run["summary"]["score"],
        "outcomes": {
            r["id"]: r["state"] for r in run["checks"] if r["state"] in ("passed", "failed", "error")
        },
    }
    return submit(store, run["target"], cfg, parent)


@router.delete("/runs/{uid}", status_code=204)
def delete_run(uid: UUID, store: Owner):
    store.remove("run", uid.hex)
    audit(store, "delete_run", uid.hex)


@router.get("/runs/{uid}/report/{kind}")
def export(uid: UUID, kind: Literal["html", "md", "json"], store: Owner):
    run = store.get("run", uid.hex)
    if run["state"] not in engine.TERMINAL:
        raise HTTPException(409, "Report is still in progress")
    return {"content": reports.export(run, kind)}
