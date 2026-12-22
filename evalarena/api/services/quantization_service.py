"""Bound the existing offline GPT-2 benchmark without mutating the serving model."""

from importlib.util import find_spec
import json
from pathlib import Path
import subprocess
import sys
from threading import Lock

import psutil

CHECKPOINT = Path("checkpoints/evalarena-gpt2")
_slot = Lock()


def unavailable_reason() -> str | None:
    if find_spec("torchao") is None:
        return "This API runtime lacks torchao. Use a runtime with the existing quantization dependencies."
    if not all((CHECKPOINT / name).is_file() for name in ("config.json", "model.safetensors", "tokenizer.json")):
        return "The local EvalArena GPT-2 checkpoint is unavailable."
    # The benchmark holds a float model, a copy, serialization buffers and inference workspace.
    free = psutil.virtual_memory().available
    cgroup = Path("/sys/fs/cgroup")
    try:
        if (cgroup / "memory.max").exists():
            limit = (cgroup / "memory.max").read_text().strip()
            if limit != "max":
                free = min(free, int(limit) - int((cgroup / "memory.current").read_text()))
    except (OSError, ValueError):
        return "Unable to verify the container memory budget."
    if free < 3 * 1024**3:
        return "The benchmark needs at least 3 GiB of available memory."
    return None


def run_quantization(runs: int) -> dict:
    if not _slot.acquire(blocking=False):
        raise BlockingIOError("A quantization benchmark is already running.")
    try:
        # The existing runner sets PyTorch thread counts. Keep those changes and
        # model copies out of the API process and enforce a wall-clock timeout.
        result = subprocess.run(
            [sys.executable, "-m", "evalarena.api.services.quantization_service", str(runs)],
            check=True, timeout=120, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        )
        return json.loads(result.stdout)
    finally:
        _slot.release()


if __name__ == "__main__":
    from scripts.persist_optimization_benchmark import measure_quantization

    count = int(sys.argv[1])
    if not 1 <= count <= 5:
        raise ValueError("Invalid run count")
    report, _ = measure_quantization(CHECKPOINT, count)
    print(json.dumps(report, allow_nan=False))
