# Verifies the audit inventory and rejects incomplete coverage or unknown torch builds.

import json

import pytest

from scripts.audit_dependencies import (
    build_inventory,
    validate_coverage,
    vendor_findings,
    write_inventory,
)


@pytest.fixture
def torch_report():
    return {
        "version": "1",
        "install": [
            {
                "metadata": {"name": "torch", "version": "2.15.0+cpu"},
                "requested": True,
                "download_info": {
                    "url": "https://download-r2.pytorch.org/whl/cpu/torch-2.15.0%2Bcpu-cp313-cp313-win_amd64.whl",
                    "archive_info": {"hashes": {"sha256": "a" * 64}},
                },
            }
        ],
    }


def test_pins_the_complete_inventory_and_preserves_the_cpu_build(tmp_path, torch_report):
    inventory = build_inventory(
        [("Torch", "2.15.0+cpu"), ("Some_Package", "1.5+build2"), ("pip", "26.3")], torch_report
    )
    write_inventory(inventory, tmp_path)
    assert (
        tmp_path / "lookup.txt"
    ).read_text() == "pip==26.3\nsome-package==1.5+build2\ntorch==2.15.0\n"
    persisted = json.loads((tmp_path / "installed.json").read_text())
    assert persisted["torch"]["installed_version"] == "2.15.0+cpu"
    assert persisted["torch"]["sha256"] == "a" * 64
    assert persisted["torch"]["wheel_url"].startswith("https://download-r2.pytorch.org/")


@pytest.mark.parametrize("version", ["2.15.0+cu130", "2.15.0rc1+cpu", "2.15.0.post1+cpu", "2.14.0+cpu"])
def test_unverified_torch_versions_fail(version, torch_report):
    with pytest.raises(ValueError):
        build_inventory([("torch", version)], torch_report)


@pytest.mark.parametrize(
    "location",
    [
        "https://example.com/whl/cpu/torch-2.15.0%2Bcpu-cp313-cp313-win_amd64.whl",
        "https://download.pytorch.org/whl/other/torch-2.15.0%2Bcpu-cp313-cp313-win_amd64.whl",
    ],
)
def test_untrusted_location_fails(location, torch_report):
    torch_report["install"][0]["download_info"]["url"] = location
    with pytest.raises(ValueError):
        build_inventory([("torch", "2.15.0+cpu")], torch_report)


def test_duplicate_or_removed_runtime_package_fails():
    for package in [("Torch", "2.15.0"), ("chromadb", "1.5.9")]:
        with pytest.raises(ValueError):
            build_inventory([("torch", "2.15.0"), package], {})


def test_coverage_checks_exact_versions_ignores_no_package_and_preserves_findings():
    inventory = build_inventory([("torch", "2.15.0"), ("pgvector", "0.5.1")], {})
    torch = {"name": "torch", "version": "2.15.0", "vulns": [{"id": "demo"}]}
    pgvector = {"name": "pgvector", "version": "0.5.1", "vulns": []}
    assert validate_coverage(inventory, {"dependencies": [torch, pgvector]}) == 1
    for reports in (
        [torch],
        [torch, torch],
        [torch, {**pgvector, "version": "0.5.0"}],
        [torch, {**pgvector, "skip_reason": "missing from PyPI"}],
    ):
        with pytest.raises(ValueError):
            validate_coverage(inventory, {"dependencies": reports})


def test_vendor_advisory_uses_stated_fixed_release_and_vendor_package_name():
    advisory = {
        "ghsa_id": "demo",
        "vulnerabilities": [
            {
                "package": {"ecosystem": "pip", "name": "pytorch"},
                "vulnerable_version_range": ">= 2.14.0",
                "patched_versions": "2.15.0",
            }
        ],
    }
    assert vendor_findings("2.14.1", [advisory]) == ["demo"]
    assert vendor_findings("2.15.0", [advisory]) == []


def test_pytorch_file_read_advisory_fixed_releases():
    advisory = {
        "ghsa_id": "GHSA-v32g-mr63-3j83",
        "vulnerabilities": [
            {
                "package": {"ecosystem": "pip", "name": "torch"},
                "vulnerable_version_range": ">=2.14.0",
                "patched_versions": "2.15.0",
            }
        ],
    }

    assert vendor_findings("2.14.1", [advisory]) == [
        "GHSA-v32g-mr63-3j83"
    ]
    assert vendor_findings("2.15.0", [advisory]) == []
    assert vendor_findings("2.16.0", [advisory]) == []
