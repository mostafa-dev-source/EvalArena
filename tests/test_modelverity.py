"""Offline tests for the ModelVerity workflow. No models downloaded or provider calls made."""

import json
import struct
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from evalarena.api.routers.verity import Connection, Evaluation, Retest
from evalarena.verity import artifacts, benchmarks, engine, providers, reports
from evalarena.verity.resources import pressure

CONFIG = {"profile": "quick", "tests": [], "use_case": "", "prefix": "", "max_tokens": 32}
TARGET = {"provider": "test", "model": "unit"}
SAMPLE = {"available_mib": 8192, "rss_mib": 123, "disk_mib": 9500}


@pytest.fixture(autouse=True)
def ready(monkeypatch):
    monkeypatch.setattr(engine, "resources", lambda: SAMPLE.copy())
    monkeypatch.setitem(
        providers.ADAPTERS, "test", ("Test", lambda model, prompt, n: {"generated_text": "ORBIT"})
    )


def tick(run, private=None):
    engine.prepare(run)
    run["state"] = "running"
    return engine.advance("user", run, private or {})


def complete(config=None, target=None, private=None):
    run = engine.create(target or TARGET, config or CONFIG)
    for _ in range(40):
        tick(run, private)
        if run["state"] in engine.TERMINAL:
            break
    assert run["state"] in engine.TERMINAL
    return run


def test_correctness_and_skip_accounting():
    run = complete()
    assert run["summary"]["score"] == 25
    assert run["summary"]["tested"] == 4
    assert run["summary"]["skipped"] == 20
    assert run["summary"]["patterns"]
    assert len(reports.sections(run)) == 24
    assert reports.proposal(run)["settings"]["prefix"]
    assert all(f["evidence"] and f["confidence"] and f["verify"] for f in run["findings"])


def test_real_numeric_inference():
    weights = {"weights": [[0, 0, 0, 0]] * 3, "bias": [1, 0, 0]}
    meta, private = artifacts.inspect_file("iris.json", json.dumps(weights).encode())
    run = complete(target={"provider": "file", "model": "iris", **meta}, private=private)
    assert run["summary"]["score"] == 50
    check = next(r for r in run["checks"] if r["id"] == "classification")
    assert check["metrics"]["samples"] == 30
    assert check["metrics"]["accuracy"] == pytest.approx(10 / 30)
    def assert_no_private_parameters(value):
        if isinstance(value, dict):
            assert not {"weights", "weight", "bias"} & value.keys()
            for child in value.values():
                assert_no_private_parameters(child)
        elif isinstance(value, list):
            for child in value:
                assert_no_private_parameters(child)

    assert_no_private_parameters(json.loads(reports.export(run, "json")))
    assert "Predicted counts [30, 0, 0]" in run["findings"][0]["observed"]


def test_tensor_classifier_and_invalid_coefficients():
    header = json.dumps(
        {
            "bias": {"dtype": "F32", "shape": [3], "data_offsets": [0, 12]},
            "weight": {"dtype": "F32", "shape": [3, 4], "data_offsets": [12, 60]},
        }
    ).encode()
    start = struct.pack("<Q", len(header)) + header
    meta, private = artifacts.inspect_file(
        "iris.safetensors", start + struct.pack("<15f", 1, *([0] * 14))
    )
    assert meta["container"] == "SafeTensors"
    assert private["bias"] == [1, 0, 0]
    run = complete(target={"provider": "file", "model": "iris", **meta}, private=private)
    assert run["summary"]["tested"] == 2 and run["summary"]["score"] == 50
    with pytest.raises(ValueError):
        artifacts.inspect_file(
            "iris.safetensors", start + struct.pack("<15f", float("nan"), *([0] * 14))
        )


def test_operator_price_and_profile_budget(monkeypatch):
    monkeypatch.setenv("MODELVERITY_PRICES", '{"test/unit":[1,2]}')
    run = engine.create(TARGET, CONFIG)
    assert run["calls_planned"] == 4 and run["token_budget"] == 256
    assert run["estimated_usd"] == pytest.approx((run["input_estimate"] + 512) / 1e6)
    assert len(run["suite_sha256"]) == 64
    monkeypatch.setenv("MODELVERITY_PRICES", '{"test/unit":[-1,2]}')
    assert engine.create(TARGET, CONFIG)["estimated_usd"] is None


def test_endpoint_change_blocks_saved_connection(monkeypatch):
    config = '{"custom":{"protocol":"rest","url":"https://first.example/api","label":"API"}}'
    monkeypatch.setenv("MODELVERITY_ENDPOINTS", config)
    private = {"destination": providers.destination("custom")}
    monkeypatch.setenv("MODELVERITY_ENDPOINTS", config.replace("first", "second"))
    with pytest.raises(ValueError, match="Provider changed"):
        providers.complete("owner", {"provider": "custom", "model": "test"}, private, "query", 32)


def test_resource_limited_retrieval(monkeypatch):
    monkeypatch.setattr(engine, "resources", lambda: {**SAMPLE, "available_mib": 1024})
    run = complete({**CONFIG, "profile": "custom", "tests": ["retrieval"]})
    retrieval = next(row for row in run["checks"] if row["id"] == "retrieval")
    assert "1536 MiB" in retrieval["reason"]
    assert run["summary"]["score"] is None


def test_platform_error_excluded_from_score(monkeypatch):
    def check(owner, run, row, private):
        if row["id"] == "retrieval":
            raise RuntimeError("index unavailable")
        return {"state": "passed"}

    monkeypatch.setattr(benchmarks, "evaluate", check)
    run = complete({**CONFIG, "profile": "custom", "tests": ["instruction", "retrieval"]})
    assert run["summary"]["score"] == 100
    assert run["summary"]["errors"] == 1
    assert reports.proposal(run) is None


def test_retest_changes_and_rollback():
    baseline = complete()
    settings = reports.proposal(baseline)["settings"]
    config = {**CONFIG, **settings}
    parent = {
        "id": baseline["id"],
        "settings": {"prefix": "", "max_tokens": 32},
        "outcomes": {"math": "passed", "instruction": "failed"},
    }
    run = engine.create(TARGET, config, parent)
    while run["state"] not in engine.TERMINAL:
        tick(run)
    assert {d["change"] for d in run["summary"]["comparison"]} == {"improved", "regressed"}
    assert reports.proposal(run)["settings"] == parent["settings"]
    assert baseline["config"] == CONFIG
    with pytest.raises(ValidationError):
        Retest(action="apply", approved=1)


def test_irrelevant_checks_and_no_score():
    run = complete(target={"provider": "file", "model": "x", "format": "GGUF"})
    assert run["summary"]["score"] is None
    assert all(r["reason"] for r in run["checks"])
    assert reports.proposal(run) is None


def test_custom_dependencies():
    rows = benchmarks.plan(TARGET, {**CONFIG, "profile": "custom", "tests": ["consistency"]})
    assert [r["id"] for r in rows if r["state"] == "pending"] == ["instruction", "consistency"]


def test_owner_control_boundaries():
    run = engine.create(TARGET, CONFIG)
    engine.control(run, "pause")
    assert run["state"] == "paused"
    engine.control(run, "resume")
    engine.control(run, "cancel")
    assert run["state"] == "cancelled" and run["summary"]["score"] is None
    with pytest.raises(ValueError):
        engine.control(run, "resume")


def test_pressure_is_not_success(monkeypatch):
    assert pressure(
        {"provider": "ollama", "size_bytes": 2_000_000_000}, {**SAMPLE, "available_mib": 1024}
    )
    monkeypatch.setattr(engine, "resources", lambda: {**SAMPLE, "disk_mib": 1024})
    run = complete()
    assert run["admission_waits"] == 3 and run["state"] == "blocked"
    assert run["summary"]["score"] is None


def test_retry_and_no_raw_exception(monkeypatch):
    def timeout(*_args):
        raise TimeoutError("sensitive")

    monkeypatch.setattr(providers, "complete", timeout)
    run = complete()
    assert run["checks"][0]["attempts"] == 2 and run["state"] == "failed"
    assert run["summary"]["score"] == 0 and run["summary"]["errors"] == 1
    assert "sensitive" not in reports.export(run, "json")


@pytest.mark.parametrize("candidate", ["{}", "null", '{"ok":1}', '{"ok":true,"ok":true}', "text"])
def test_strict_json(candidate):
    assert not benchmarks.matches("json", candidate, '{"ok":true}')


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("x.pt", b"abcd"),
        ("x.safetensors", b"bad"),
        ("x.gguf", b"GGUF"),
        ("model.json", b'{"weights":[],"bias":[]}'),
        ("a.onnx", b"random"),
        ("a.json", b'{"weights":null,"weights":null}'),
    ],
)
def test_reject_untrusted_files(name, data):
    with pytest.raises(ValueError):
        artifacts.inspect_file(name, data)


def test_tensor_and_lora_metadata_only():
    head = json.dumps(
        {"layer.lora_A.weight": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}
    ).encode()
    raw = struct.pack("<Q", len(head)) + head + bytes(4)
    meta, private = artifacts.inspect_file("adapter.safetensors", raw)
    assert meta["format"] == "LoRA SafeTensors" and private is None
    with pytest.raises(ValueError):
        artifacts.inspect_file("broken.safetensors", raw[:-1])


def test_report_escapes_evidence(monkeypatch):
    monkeypatch.setitem(providers.ADAPTERS, "test", ("Test", lambda *_: {"generated_text": "<b>no</b>"}))
    run = complete()
    html = reports.export(run, "html")
    assert "<b>no</b>" not in html and "&lt;b&gt;" in html
    assert len(json.loads(reports.export(run, "json"))["sections"]) == 24
    assert reports.export(run, "md").count("## ") == 24


def test_closed_when_no_vault(monkeypatch):
    monkeypatch.delenv("MODELVERITY_VAULT_KEY", raising=False)
    with pytest.raises(ValueError):
        providers.seal("alice", "model", "private")
    with pytest.raises(ValidationError):
        Connection(provider="openai", model="model", url="https://example.org")
    with pytest.raises(ValidationError):
        Evaluation(provider="local", model="x", profile="custom", tests=["unknown"])
    with pytest.raises(ValidationError):
        Retest(action="apply", approved=False)


@pytest.mark.parametrize(
    "provider,response",
    [
        ("openai", {"choices": [{"message": {"content": "ok"}}]}),
        ("anthropic", {"content": [{"text": "ok"}]}),
        ("gemini", {"candidates": [{"content": {"parts": [{"text": "ok"}]}}]}),
        ("huggingface", {"choices": [{"message": {"content": "ok"}}]}),
    ],
)
def test_wire_contract(monkeypatch, provider, response):
    from contextlib import nullcontext

    observed = {}

    def stream(method, url, **kwargs):
        observed.update(url=url, **kwargs)
        return nullcontext(
            SimpleNamespace(status_code=200, iter_bytes=lambda size: [json.dumps(response).encode()])
        )

    monkeypatch.setattr(
        providers.httpx, "Client", lambda **kwargs: nullcontext(SimpleNamespace(stream=stream))
    )
    result = providers.hosted(provider, "model", "key", "question", 32)
    assert result["generated_text"] == "ok" and observed["url"].startswith("https://")
    assert "key" not in observed["url"]
