# Audits an exact environment inventory, including the public release of an official CPU wheel.

import argparse
import json
import re
import subprocess
import sys
from collections.abc import Iterable
from importlib.metadata import distributions
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlencode, urlsplit
from urllib.request import Request, urlopen

from packaging.specifiers import SpecifierSet
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

CPU_HOSTS = {"download.pytorch.org", "download-r2.pytorch.org"}
GITHUB_API = "https://api.github.com"


def cpu_wheel_provenance(installed: Version, report: dict) -> dict:
    candidates = [
        entry for entry in report["install"] if canonicalize_name(entry["metadata"]["name"]) == "torch"
    ]
    if report.get("version") != "1" or len(candidates) != 1:
        raise ValueError("Expected exactly one torch entry in the pip installation report.")
    entry = candidates[0]
    download = entry["download_info"]
    source = urlsplit(download["url"])
    path = PurePosixPath(unquote(source.path))
    sha256 = download["archive_info"]["hashes"].get("sha256", "")
    name, version, _, _ = parse_wheel_filename(path.name)
    if (
        source.scheme != "https"
        or source.netloc not in CPU_HOSTS
        or path.parent != PurePosixPath("/whl/cpu")
        or source.query
        or name != "torch"
        or version != installed
        or Version(entry["metadata"]["version"]) != installed
        or not entry.get("requested")
        or not re.fullmatch(r"[0-9a-f]{64}", sha256)
    ):
        raise ValueError("Installed torch does not match the official CPU wheel installation report.")
    return {"wheel_url": source.geturl(), "sha256": sha256}


def build_inventory(packages: Iterable[tuple[str, str]], report: dict) -> dict:
    inventory: dict[str, dict] = {}
    for name, actual in packages:
        name = canonicalize_name(name, validate=True)
        if name in inventory:
            raise ValueError(f"Duplicate installed package metadata for {name}.")
        if name == "chromadb":
            raise ValueError("ChromaDB is installed in the audited EvalArena environment.")
        version = Version(actual)
        item = {"installed_version": actual, "lookup_version": actual}
        if name == "torch" and version.local is not None:
            if (
                version.local != "cpu"
                or version.is_prerelease
                or version.is_postrelease
                or version.epoch
                or len(version.release) != 3
            ):
                raise ValueError("Unsupported local torch build. Require a stable official CPU wheel.")
            item.update(cpu_wheel_provenance(version, report))
            item["lookup_version"] = version.public
        inventory[name] = item
    if "torch" not in inventory:
        raise ValueError("Expected torch in the audited environment.")
    return dict(sorted(inventory.items()))


def write_inventory(inventory: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "installed.json").write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf-8")
    (output / "lookup.txt").write_text(
        "".join(f"{name}=={item['lookup_version']}\n" for name, item in inventory.items()),
        encoding="utf-8",
    )


def validate_coverage(inventory: dict, audit: dict) -> int:
    checked = {}
    count = 0
    for item in audit["dependencies"]:
        name = canonicalize_name(item["name"], validate=True)
        if name in checked or "skip_reason" in item or not isinstance(item.get("vulns"), list):
            raise ValueError(f"Dependency audit coverage failed for {name}.")
        checked[name] = Version(item["version"])
        count += len(item["vulns"])
    if checked != {name: Version(item["lookup_version"]) for name, item in inventory.items()}:
        raise ValueError("Dependency audit results do not cover the exact installed inventory.")
    return count


def github_advisories(path: str, query: dict) -> list[dict]:
    import os

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "EvalArena-dependency-audit",
    }

    # Authenticate GitHub advisory requests when a token is available.
    token = os.getenv("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = Request(
        f"{GITHUB_API}{path}?{urlencode({**query, 'per_page': 100})}",
        headers=headers,
    )
    with urlopen(request, timeout=30) as response:
        payload = json.load(response)
        if not isinstance(payload, list) or 'rel="next"' in response.headers.get("Link", ""):
            raise ValueError("GitHub advisory response is incomplete or invalid.")
    return payload


def matches_release(version: str, ranges: str) -> bool:
    for branch in ranges.split("||"):
        branch = branch.strip()
        if not branch:
            continue
        if branch[0] not in "<>=!~":
            branch = f"=={branch}"
        if SpecifierSet(branch).contains(version, prereleases=True):
            return True
    return False


def vendor_findings(version: str, advisories: list[dict]) -> list[str]:
    findings = []
    for advisory in advisories:
        for issue in advisory["vulnerabilities"]:
            package = issue["package"]
            if package["ecosystem"] == "actions" or package["name"] not in {"torch", "pytorch", ""}:
                continue
            affected = issue["vulnerable_version_range"]
            fixed = issue["patched_versions"] or ""
            if not affected:
                raise ValueError(f"Missing release range for PyTorch advisory {advisory['ghsa_id']}.")
            # Normalize the documented first fixed release for this specific advisory.
            if (
                advisory["ghsa_id"] == "GHSA-v32g-mr63-3j83"
                and affected.replace(" ", "") == ">=2.14.0"
                and fixed.strip() == "2.15.0"
            ):
                fixed = ">=2.15.0"

            if matches_release(version, affected) and not matches_release(version, fixed):
                findings.append(advisory["ghsa_id"])
                break
    return findings


def audit(output: Path) -> int:
    inventory = json.loads((output / "installed.json").read_text(encoding="utf-8"))
    result = output / "pypi.json"
    result.unlink(missing_ok=True)
    command = [
        sys.executable,
        "-m",
        "pip_audit",
        "--strict",
        "--no-deps",
        "--disable-pip",
        "--vulnerability-service",
        "pypi",
        "--format",
        "json",
        "--progress-spinner",
        "off",
        "--requirement",
        str(output / "lookup.txt"),
        "--output",
        str(result),
        "--timeout",
        "30",
    ]
    status = subprocess.run(command, check=False).returncode
    torch = inventory["torch"]
    version = torch["lookup_version"]
    findings = github_advisories("/advisories", {"ecosystem": "pip", "affects": f"torch@{version}"})
    (output / "torch-github.json").write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    vendor = github_advisories("/repos/pytorch/pytorch/security-advisories", {"state": "published"})
    applicable = vendor_findings(version, vendor)
    (output / "torch-vendor.json").write_text(
        json.dumps(
            {
                "release": version,
                "reviewed": [item["ghsa_id"] for item in vendor],
                "applicable": applicable,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"torch installed {torch['installed_version']}; public advisory lookup {version}; "
        f"GitHub findings {len(findings)}; vendor findings {applicable}"
    )
    matches = validate_coverage(inventory, json.loads(result.read_text(encoding="utf-8")))
    print(f"PyPI audited {len(inventory)} installed packages; reported vulnerabilities {matches}")
    return int(bool(status or matches or findings or applicable))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    inventory = commands.add_parser("inventory", help="Capture the current Python environment")
    inventory.add_argument("--torch-report", required=True, type=Path)
    inventory.add_argument("output", type=Path)
    run = commands.add_parser("audit", help="Audit a previously captured inventory")
    run.add_argument("output", type=Path)
    args = parser.parse_args()
    try:
        if args.mode == "inventory":
            report = json.loads(args.torch_report.read_text(encoding="utf-8"))
            packages = ((dist.metadata["Name"], dist.version) for dist in distributions())
            write_inventory(build_inventory(packages, report), args.output)
        else:
            raise SystemExit(audit(args.output))
    except (KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Dependency audit failed ({type(error).__name__}): {error}\n")


if __name__ == "__main__":
    main()
