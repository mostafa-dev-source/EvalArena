"""Admission checks apply to the process that actually performs inference."""

import os
import shutil
from pathlib import Path

import psutil

MIB = 1024**2


def resources() -> dict:
    free = psutil.virtual_memory().available
    root = Path("/sys/fs/cgroup")
    try:
        if (root / "memory.max").exists():
            limit = (root / "memory.max").read_text().strip()
            if limit != "max":
                free = min(free, int(limit) - int((root / "memory.current").read_text()))
    except (ValueError, OSError):
        free = 0
    # A container may see more memory than the host can commit.
    if os.name == "nt":
        import ctypes

        fields = (ctypes.c_ulonglong * 8)()
        fields[0] = ctypes.sizeof(fields)
        free = min(free, fields[4]) if ctypes.windll.kernel32.GlobalMemoryStatusEx(fields) else 0
    cap = int(os.getenv("MODELVERITY_AVAILABLE_MIB", "0"))
    if cap > 0:
        free = min(free, cap * MIB)
    info = {
        "available_mib": max(0, free // MIB),
        "disk_mib": shutil.disk_usage(".").free // MIB,
        "rss_mib": round(psutil.Process().memory_info().rss / MIB, 1),
        "cpu_percent": psutil.cpu_percent(interval=0.05),
        "cpu_count": psutil.cpu_count(),
        "vram_mib": None,
    }
    import sys

    torch = sys.modules.get("torch")
    if torch and torch.cuda.is_initialized():
        info["vram_mib"] = round(torch.cuda.memory_allocated() / MIB, 1)
    return info


def estimate(source: dict) -> int:
    size = source.get("size_bytes") or 0
    if source["provider"] == "ollama":
        return max(1024, int(size / MIB * 1.35) + 650) if size else 4096
    if source["provider"] in {"local", "fine-tuned"}:
        return max(1152, int(size / MIB * 2.5) + 384)
    return 256


def pressure(source: dict, sample: dict) -> str | None:
    if sample["disk_mib"] < 8192:
        return "Less than 8 GiB free on the execution volume."
    if sample["available_mib"] < estimate(source):
        return f"Estimated {estimate(source)} MiB required, {sample['available_mib']} MiB available."
    return None
