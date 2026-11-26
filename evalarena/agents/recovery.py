"""Bounded recovery, circuit breaking and durable local execution checkpoints."""

from collections.abc import Callable, Mapping
from contextlib import closing
from hashlib import sha256
import json
import logging
from pathlib import Path
import sqlite3
from threading import Lock
from time import monotonic, sleep
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from evalarena.agents.planning import Execution, Object, Operation, Plan, PlanExecutor, TaskResult, action_key
from evalarena.agents.timed_runner import CapacityExceeded, OperationTimeout, TimedRunner

logger = logging.getLogger(__name__)
Failure = Literal["transient", "permanent", "ambiguous", "invalid_model_output", "circuit_open"]


class InvalidModelOutput(ValueError):
    pass


class AmbiguousExecution(RuntimeError):
    pass


class CorruptCheckpoint(ValueError):
    pass


def classify(error: Exception) -> Failure:
    if isinstance(error, (AmbiguousExecution, OperationTimeout)):
        return "transient" if isinstance(error, OperationTimeout) and not error.started else "ambiguous"
    if isinstance(error, InvalidModelOutput):
        return "invalid_model_output"
    if isinstance(error, (ConnectionError, TimeoutError, CapacityExceeded)):
        return "transient"
    # HTTP transport exceptions do not inherit from Python's ConnectionError.
    from httpx import TransportError

    if isinstance(error, TransportError) or getattr(error, "status_code", None) in (429, 502, 503, 504):
        return "transient"
    return "permanent"


class RetryPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)
    attempts: int = Field(default=3, ge=1, le=10)
    base_delay: float = Field(default=0.05, ge=0, le=60)
    max_delay: float = Field(default=1, ge=0, le=60)
    timeout: float | None = Field(default=None, gt=0)


class CircuitBreaker:
    """Admit a single probe once an open circuit reaches its cooldown."""

    def __init__(self, failures: int = 3, cooldown: float = 2, clock=monotonic):
        if failures < 1 or cooldown <= 0:
            raise ValueError("Circuit parameters must be positive.")
        self.limit, self.cooldown, self.clock = failures, cooldown, clock
        self.count = 0
        self.open_since = None
        self.probing = False
        self.lock = Lock()

    def admit(self) -> bool:
        with self.lock:
            if self.open_since is None:
                return True
            if self.probing or self.clock() - self.open_since < self.cooldown:
                return False
            self.probing = True
            return True

    def finish(self, succeeded: bool, *, operational_fault: bool = True) -> None:
        with self.lock:
            if succeeded:
                self.count = 0
                self.open_since = None
            elif operational_fault:
                self.count += 1
                if self.probing or self.count >= self.limit:
                    self.open_since = self.clock()
            self.probing = False


class RecoveryEvent(BaseModel):
    phase: Literal["attempt", "failure", "backoff", "fallback", "success", "blocked"]
    attempt: int
    failure: Failure | None = None
    detail: str | None = None


class RecoveryResult(BaseModel):
    status: Literal["completed", "degraded", "failed", "ambiguous"]
    value: JsonValue = None
    events: list[RecoveryEvent]
    attempts: int
    latency_ms: float


class Recovery:
    def __init__(self, policy: RetryPolicy | None = None, *, circuit: CircuitBreaker | None = None,
                 runner: TimedRunner | None = None, delay=sleep, clock=monotonic):
        self.policy = policy or RetryPolicy()
        self.circuit = circuit or CircuitBreaker()
        self._owns_runner = runner is None and self.policy.timeout is not None
        self.runner = TimedRunner() if self._owns_runner else runner
        self.delay, self.clock = delay, clock

    def run(self, primary: Callable[[], JsonValue], *, idempotent: bool = False,
            fallback: Callable[[], JsonValue] | None = None) -> RecoveryResult:
        start = self.clock()
        attempts = 0
        events = []

        def emit(phase, failure=None, detail=None):
            event = RecoveryEvent(phase=phase, attempt=attempts, failure=failure, detail=detail)
            events.append(event)
            logger.info("agent_recovery", extra={"phase": phase, "attempt": attempts, "failure": failure})

        def result(status, value=None):
            return RecoveryResult(status=status, value=value, events=events, attempts=attempts,
                                  latency_ms=(self.clock() - start) * 1000)

        def invoke(call):
            value = (self.runner.run(call, self.policy.timeout)
                     if self.policy.timeout is not None else call())
            return json.loads(json.dumps(value, allow_nan=False))

        while attempts < self.policy.attempts:
            if not self.circuit.admit():
                emit("blocked", "circuit_open")
                break
            attempts += 1
            emit("attempt")
            try:
                value = invoke(primary)
            except Exception as error:
                failure = classify(error)
                emit("failure", failure, type(error).__name__)
                self.circuit.finish(False, operational_fault=failure in ("transient", "ambiguous"))
                if failure == "ambiguous":
                    return result("ambiguous")
                if not idempotent or failure not in ("transient", "invalid_model_output"):
                    break
                if attempts < self.policy.attempts:
                    wait = min(self.policy.max_delay, self.policy.base_delay * (2 ** (attempts - 1)))
                    emit("backoff", detail=str(wait))
                    self.delay(wait)
            else:
                self.circuit.finish(True)
                emit("success")
                return result("completed", value)
        if idempotent and fallback is not None:
            emit("fallback")
            try:
                value = invoke(fallback)
            except Exception as error:
                failure = classify(error)
                emit("failure", failure, type(error).__name__)
                if failure == "ambiguous":
                    return result("ambiguous")
            else:
                emit("success")
                return result("degraded", value)
        return result("failed")

    def close(self) -> None:
        if self._owns_runner:
            self.runner.close()


def local_model_recovery(models, prompt: str, schema: type[BaseModel],
                         recovery: Recovery) -> RecoveryResult:
    """Try a primary model and optionally one separate local provider/model."""
    if not 1 <= len(models) <= 2:
        raise ValueError("Provide a primary model and at most one fallback.")

    def call(model):
        try:
            output = model.structured(prompt, schema)
        except ValidationError as error:
            raise InvalidModelOutput("Structured output failed validation.") from error
        return {"model": model.model, "output": output.model_dump(mode="json")}

    return recovery.run(lambda: call(models[0]), idempotent=True,
                        fallback=(lambda: call(models[1])) if len(models) == 2 else None)


class Checkpoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    version: Literal[1] = 1
    original: str
    active_plan: Plan
    completed: dict[str, TaskResult]


class CheckpointStore:
    """Persist progress and locally reconcile completed calls by stable keys.

    A claimed key that has no durable outcome is ambiguous after interruption.
    That key is withheld from automatic replay even if its process has exited.
    """

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as database:
            database.executescript("""
                CREATE TABLE IF NOT EXISTS checkpoint (
                    id TEXT PRIMARY KEY, data TEXT NOT NULL, digest TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS operation (
                    id TEXT PRIMARY KEY, status TEXT NOT NULL, result TEXT
                );
            """)

    def _connect(self):
        return sqlite3.connect(self.path, isolation_level=None, timeout=10)

    def load(self, run_id: str) -> Checkpoint | None:
        try:
            with closing(self._connect()) as database:
                row = database.execute("SELECT data, digest FROM checkpoint WHERE id = ?", (run_id,)).fetchone()
            if row is None:
                return None
            data, digest = row
            if sha256(data.encode()).hexdigest() != digest:
                raise CorruptCheckpoint("Checkpoint integrity check failed.")
            return Checkpoint.model_validate_json(data)
        except (sqlite3.DatabaseError, ValidationError) as error:
            raise CorruptCheckpoint("Checkpoint cannot be read safely.") from error

    def save(self, run_id: str, checkpoint: Checkpoint) -> None:
        data = checkpoint.model_dump_json()
        with closing(self._connect()) as database:
            database.execute("INSERT INTO checkpoint VALUES (?, ?, ?) ON CONFLICT(id) "
                             "DO UPDATE SET data = excluded.data, digest = excluded.digest",
                             (run_id, data, sha256(data.encode()).hexdigest()))

    def once(self, key: str, call: Callable[[], JsonValue]) -> JsonValue:
        with closing(self._connect()) as database:
            database.execute("BEGIN IMMEDIATE")
            row = database.execute("SELECT status, result FROM operation WHERE id = ?", (key,)).fetchone()
            if row is None:
                database.execute("INSERT INTO operation VALUES (?, 'started', NULL)", (key,))
            database.commit()
        if row is not None:
            if row[0] == "completed":
                return json.loads(row[1])
            raise AmbiguousExecution("A prior claim has no verified successful outcome.")
        value = call()
        serialized = json.dumps(value, allow_nan=False)
        with closing(self._connect()) as database:
            database.execute("UPDATE operation SET status = 'completed', result = ? WHERE id = ?",
                             (serialized, key))
        return json.loads(serialized)


def run_checkpointed(executor: PlanExecutor, plan: Plan, store: CheckpointStore,
                     run_id: str, *, replan=None, cancellation=None) -> Execution:
    original = sha256(plan.model_dump_json().encode()).hexdigest()
    checkpoint = store.load(run_id)
    if checkpoint is not None and checkpoint.original != original:
        raise ValueError("The checkpoint belongs to a different plan.")
    active = checkpoint.active_plan if checkpoint else plan
    completed = dict(checkpoint.completed) if checkpoint else {}

    def persist():
        store.save(run_id, Checkpoint(original=original, active_plan=active, completed=completed))

    def track(result: TaskResult):
        if result.status == "succeeded":
            completed[result.task_id] = result
            persist()

    def change(current: Plan, results: Mapping[str, TaskResult]) -> Plan:
        # The executor validates the replacement before it writes a checkpoint.
        from evalarena.agents.planning import validate_operations

        nonlocal active
        proposed = replan(current, results)
        validate_operations(proposed, executor.operations, executor.required)
        executor._validate_replacement(current, proposed, results)
        active = proposed
        persist()
        return proposed

    def durable(name: str, operation: Operation) -> Operation:
        def handle(arguments: Object) -> JsonValue:
            encoded = json.dumps([run_id, action_key(name, arguments)])
            key = sha256(encoded.encode()).hexdigest()
            return store.once(key, lambda: operation.handler(arguments))
        return Operation(handle, parallel_safe=operation.parallel_safe, deduplicate=operation.deduplicate)

    persist()
    wrapped = PlanExecutor({name: durable(name, op) for name, op in executor.operations.items()},
                           executor.budget, required=executor.required)
    return wrapped.execute(active, replan=change if replan else None, cancellation=cancellation,
                           progress=track, restored=completed)
