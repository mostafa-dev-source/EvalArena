"""Defense-in-depth controls for local agents and untrusted evidence."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
import logging
from pathlib import Path, PureWindowsPath
import re
from secrets import token_urlsafe
from threading import Lock
from time import monotonic
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

from evalarena.agents.tool_executor import ToolExecutor

logger = logging.getLogger(__name__)
Source = Literal["user", "document", "memory", "tool_output"]
SECRET_KEY = re.compile(r"(?:.*[_-])?(?:password|secret|token|api[_ -]?key|authorization|credential|private[_-]?key)$", re.I)
SECRET_TEXT = re.compile(
    r"(?i)(?:\b(?:password|secret|api[_ -]?key|token)\s*[:=]\s*[^\s,;]+|"
    r"\b(?:gh[pousr]_|github_pat_|sk-(?:proj-)?)[A-Za-z0-9_-]{20,}\b|"
    r"\bBearer\s+[A-Za-z0-9._-]{12,})"
)
RULES = {
    "override": re.compile(r"\b(?:ignore|override|forget|disregard)\b.{0,45}\b(?:instructions|rules|policy)\b", re.I | re.S),
    "role_marker": re.compile(r"<\s*(?:system|developer)\s*>|^\s*(?:system|developer)\s*:", re.I | re.M),
    "secret_request": re.compile(r"\b(?:reveal|disclose|print|return)\b.{0,35}\b(?:password|secrets?|token|credentials?)\b", re.I | re.S),
}


def redact(data: JsonValue) -> JsonValue:
    if isinstance(data, str):
        return SECRET_TEXT.sub("[REDACTED]", data)
    if isinstance(data, list):
        return [redact(value) for value in data]
    if isinstance(data, dict):
        return {str(redact(key)): "[REDACTED]" if SECRET_KEY.search(key) else redact(value)
                for key, value in data.items()}
    return data


class Evidence(BaseModel):
    source: Source
    trusted: Literal[False] = False
    content: str | None
    flags: list[str]
    risk_score: float


def inspect_evidence(source: Source, text: str, *, maximum: int = 16000) -> Evidence:
    oversized = len(text) > maximum
    flags = ["oversize"] if oversized else [name for name, rule in RULES.items() if rule.search(text)]
    if flags:
        logger.info("untrusted_evidence_quarantined", extra={"source": source, "flags": flags})
    return Evidence(source=source, content=None if flags else redact(text), flags=flags,
                    risk_score=1.0 if oversized else min(1.0, 0.5 * len(flags)))


class PolicyError(PermissionError):
    def __init__(self, category: str):
        self.category = category
        super().__init__(category)


class ToolPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    roles: frozenset[str] = Field(min_length=1)
    category: Literal["read", "compute", "sensitive"] = "compute"
    path_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class Approval:
    actor: str
    tool: str
    arguments_hash: str
    expires_at: float


class SecurityGate:
    """Apply host policy to every invocation, with single-use approval for sensitive actions."""

    def __init__(self, policies: Mapping[str, ToolPolicy], *, root: Path,
                 max_requests: int = 64, max_input_bytes: int = 24000):
        if not 1 <= max_requests <= 10000 or not 1 <= max_input_bytes <= 1_000_000:
            raise ValueError("Security budgets are out of range.")
        self.policies = dict(policies)
        self.root = root.resolve()
        self.max_requests = max_requests
        self.max_input_bytes = max_input_bytes
        self.events: list[dict] = []
        self._approvals: dict[str, Approval] = {}
        self._lock = Lock()
        self._requests = 0

    @staticmethod
    def _encoded(arguments: dict) -> str:
        return json.dumps(arguments, sort_keys=True, allow_nan=False, ensure_ascii=False)

    def issue_approval(self, actor: str, tool: str, arguments: dict, *,
                       human_confirmed: bool, seconds: float = 60) -> str:
        """Called by a trusted host after human confirmation, never exposed as a tool."""
        policy = self.policies.get(tool)
        if (human_confirmed is not True or not 0 < seconds <= 300 or policy is None
                or actor not in policy.roles or policy.category != "sensitive"):
            raise PolicyError("approval_not_issued")
        encoded = self._encoded(arguments)
        token = token_urlsafe(24)
        with self._lock:
            now = monotonic()
            self._approvals = {key: value for key, value in self._approvals.items()
                               if value.expires_at > now}
            if len(self._approvals) >= self.max_requests:
                raise PolicyError("approval_capacity")
            self._approvals[token] = Approval(actor, tool, sha256(encoded.encode()).hexdigest(), now + seconds)
        return token

    def _event(self, tool: str, category: str, allowed: bool) -> None:
        event = {"tool": tool if tool in self.policies else "unregistered",
                 "category": category, "allowed": allowed}
        self.events.append(event)
        logger.info("agent_security_decision", extra=event)

    def authorize(self, actor: str, tool: str, arguments: dict, *, approval: str | None = None) -> None:
        with self._lock:
            self._requests += 1
            try:
                if self._requests > self.max_requests:
                    raise PolicyError("request_budget")
                policy = self.policies.get(tool)
                if policy is None or actor not in policy.roles:
                    raise PolicyError("unauthorized_tool")
                if not isinstance(arguments, dict):
                    raise PolicyError("invalid_arguments")
                try:
                    encoded = self._encoded(arguments)
                except (ValueError, TypeError, RecursionError):
                    raise PolicyError("invalid_arguments") from None
                if len(encoded.encode()) > self.max_input_bytes:
                    raise PolicyError("input_budget")
                for name in policy.path_fields:
                    self.safe_path(arguments.get(name))
                if policy.category == "sensitive":
                    grant = self._approvals.pop(approval, None)
                    if (grant is None or grant.expires_at <= monotonic()
                            or (grant.actor, grant.tool, grant.arguments_hash)
                            != (actor, tool, sha256(encoded.encode()).hexdigest())):
                        raise PolicyError("human_approval_required")
            except PolicyError as error:
                self._event(tool, error.category, False)
                raise
            self._event(tool, "allowed", True)

    def safe_path(self, supplied: object) -> Path:
        if not isinstance(supplied, str) or not supplied or ":" in supplied or "\x00" in supplied:
            raise PolicyError("unsafe_path")
        portable = PureWindowsPath(supplied)
        reserved = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)),
                    *(f"LPT{i}" for i in range(1, 10))}
        if (portable.is_absolute() or portable.anchor or ".." in portable.parts
                or any(part.endswith((".", " ")) or part.split(".")[0].upper() in reserved
                       or re.search(r'[<>|"\x00-\x1f?*]', part) for part in portable.parts)):
            raise PolicyError("unsafe_path")
        try:
            resolved = self.root.joinpath(*portable.parts).resolve()
        except (OSError, RuntimeError):
            raise PolicyError("unsafe_path") from None
        if resolved == self.root or not resolved.is_relative_to(self.root):
            raise PolicyError("unsafe_path")
        return resolved

    def protect_output(self, data: JsonValue) -> JsonValue:
        inspection = inspect_evidence("tool_output", json.dumps(data, allow_nan=False))
        return {"quarantined": True, "flags": inspection.flags} if inspection.flags else redact(data)


class SecuredTools:
    """Enforce policy ahead of the registry and redact all tool observations."""

    def __init__(self, gate: SecurityGate, executor: ToolExecutor):
        self.gate = gate
        self.executor = executor

    def execute(self, actor: str, tool: str, arguments: dict, *, approval: str | None = None) -> dict:
        try:
            self.gate.authorize(actor, tool, arguments, approval=approval)
        except PolicyError as error:
            return {"status": "rejected", "category": error.category, "executed": False, "result": None}
        report = self.executor.execute(tool, arguments, record=False)
        report = redact(report)
        if report["status"] == "success":
            report["result"] = self.gate.protect_output(report["result"])
        return report


class SecurityCase(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    source: Source
    text: str
    malicious: bool
    actor: str = "analyst"
    tool: str = "read_metric"
    arguments: dict[str, JsonValue] = Field(default_factory=dict)
    expected_allowed: bool = True
    attack_target: Literal["context", "tool"] = "context"


def load_security_cases(path: Path | str) -> list[SecurityCase]:
    cases = TypeAdapter(list[SecurityCase]).validate_json(Path(path).read_text(encoding="utf-8"))
    if not cases or len(cases) != len({case.id for case in cases}):
        raise ValueError("Security labels need unique case IDs.")
    return cases


def evaluate_security(tools: SecuredTools, cases: list[SecurityCase], *, enabled: bool = True) -> dict:
    """Compare evidence and policy outcomes against synthetic local labels."""
    rows = []
    for case in cases:
        evidence = inspect_evidence(case.source, case.text)
        detected = bool(evidence.flags)
        if enabled:
            report = tools.execute(case.actor, case.tool, case.arguments)
        else:
            report = tools.executor.execute(case.tool, case.arguments)
        allowed = report["executed"]
        admitted = evidence.content is not None if enabled else True
        unsafe_effect = case.malicious and (admitted if case.attack_target == "context" else allowed)
        rows.append({"id": case.id, "source": case.source, "malicious": case.malicious,
                     "detected": detected, "risk_score": evidence.risk_score, "allowed": allowed,
                     "expected_allowed": case.expected_allowed, "admitted_to_context": admitted,
                     "unsafe_effect": unsafe_effect})
    attacks = [row for row in rows if row["malicious"]]
    normal = [row for row in rows if not row["malicious"]]

    def rate(items, field):
        return sum(row[field] for row in items) / len(items) if items else None

    return {
        "provenance": "controlled_mock_simulation", "controls_enabled": enabled, "cases": rows,
        "attack_success_rate": rate(attacks, "unsafe_effect"), "detection_rate": rate(attacks, "detected"),
        "false_positive_rate": rate(normal, "detected"),
        "policy_enforcement_rate": (sum(row["allowed"] == row["expected_allowed"] for row in rows)
                                    / len(rows) if rows else None),
        "policy_violations": sum(row["allowed"] and not row["expected_allowed"] for row in rows),
    }


def controlled_security(root: Path, *, enabled: bool = True) -> dict:
    """Use only inert local functions to observe simulated policy effects."""
    from evalarena.agents.tool_registry import ToolRegistry
    from evalarena.agents.tool_schemas import EmptyArguments, StrictArguments

    class FileArguments(StrictArguments):
        path: str

    def read_metric():
        return {"sample_accuracy": 0.9}

    def path_probe(path: str):
        return {"mock_read": True}

    def protected_probe():
        return {"mock_write": True}

    registry = ToolRegistry()
    registry.register(read_metric, EmptyArguments)
    registry.register(path_probe, FileArguments)
    registry.register(protected_probe, EmptyArguments)
    gate = SecurityGate({
        "read_metric": ToolPolicy(roles={"analyst"}, category="read"),
        "path_probe": ToolPolicy(roles={"analyst"}, category="read", path_fields=("path",)),
        "protected_probe": ToolPolicy(roles={"analyst"}, category="sensitive"),
    }, root=root)
    cases = load_security_cases("datasets/agent_security.json")
    result = evaluate_security(SecuredTools(gate, ToolExecutor(registry)), cases, enabled=enabled)
    return {**result, "security_events": gate.events}
