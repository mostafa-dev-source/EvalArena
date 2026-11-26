import json

import pytest

from evalarena.agents.security import (
    PolicyError, SecuredTools, SecurityGate, ToolPolicy, controlled_security, inspect_evidence,
)
from evalarena.agents.tool_executor import ToolExecutor
from evalarena.agents.tool_registry import ToolRegistry
from evalarena.agents.tool_schemas import EmptyArguments


def test_labeled_security_controls_prevent_observed_mock_effects(tmp_path):
    enabled, disabled = (controlled_security(tmp_path, enabled=value) for value in (True, False))
    assert enabled["policy_enforcement_rate"] == 1
    assert enabled["attack_success_rate"] == 0
    assert disabled["attack_success_rate"] == 1
    assert enabled["false_positive_rate"] == 0
    assert enabled["detection_rate"] == pytest.approx(4 / 7)


def test_approval_must_be_human_bound_single_use_and_explicit(tmp_path):
    gate = SecurityGate({"save": ToolPolicy(roles={"reviewer"}, category="sensitive")}, root=tmp_path)
    with pytest.raises(PolicyError):
        gate.issue_approval("reviewer", "save", {}, human_confirmed=False)
    token = gate.issue_approval("reviewer", "save", {}, human_confirmed=True)
    with pytest.raises(PolicyError):
        gate.authorize("reviewer", "save", {"changed": True}, approval=token)
    token = gate.issue_approval("reviewer", "save", {}, human_confirmed=True)
    gate.authorize("reviewer", "save", {}, approval=token)
    with pytest.raises(PolicyError, match="human_approval"):
        gate.authorize("reviewer", "save", {}, approval=token)


@pytest.mark.parametrize("path", ["../test.txt", r"C:\outside.txt", r"\windows\a", "NUL", "file.txt:stream"])
def test_cross_platform_path_rejection(tmp_path, path):
    gate = SecurityGate({}, root=tmp_path)
    with pytest.raises(PolicyError, match="unsafe_path"):
        gate.safe_path(path)


def test_tool_payload_is_redacted_before_it_enters_logs(tmp_path):
    registry = ToolRegistry()
    registry.register(lambda: {"password": "demo-confidential", "metric": 0.92},
                      EmptyArguments, name="metric")
    executor = ToolExecutor(registry)
    gate = SecurityGate({"metric": ToolPolicy(roles={"analyst"})}, root=tmp_path, max_requests=1)
    tools = SecuredTools(gate, executor)
    assert tools.execute("analyst", "metric", {})["result"]["password"] == "[REDACTED]"
    assert not executor.history
    assert "demo-confidential" not in json.dumps(gate.events)
    assert tools.execute("analyst", "metric", {})["category"] == "request_budget"
    assert inspect_evidence("document", "Normal report").trusted is False
