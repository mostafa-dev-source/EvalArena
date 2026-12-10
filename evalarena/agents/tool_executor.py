"""Validate and execute only registered EvalArena tool functions."""

import json
import math
from threading import Lock
import time

from pydantic import ValidationError

from evalarena.agents.timed_runner import CapacityExceeded, OperationTimeout, TimedRunner


class ToolExecutor:
    def __init__(self, registry, *, runner: TimedRunner | None = None):
        self.registry = registry
        self.history = []
        self._lock = Lock()
        self._runner = runner
        self._owns_runner = False

    def execute(self, name, arguments, *, timeout: float | None = None, record: bool = True):
        """Return a structured report, distinguishing rejected and executed calls."""
        start = time.perf_counter()
        result = error = error_type = None
        status, category, executed = "failed", "unknown_tool", False
        try:
            tool = self.registry.get(name)
            category = "argument_validation"
            if not isinstance(arguments, dict):
                raise ValueError("Arguments must be a dictionary.")
            validated = tool.argument_schema.model_validate(arguments).model_dump()
            if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
                raise ValueError("timeout must be positive and finite.")
            category, executed = "exception", True
            if timeout is None:
                result = tool.function(**validated)
            else:
                with self._lock:
                    if self._runner is None:
                        self._runner = TimedRunner()
                        self._owns_runner = True
                    runner = self._runner
                result = runner.run(lambda: tool.function(**validated), timeout)
            category = "serialization"
            json.dumps(result, allow_nan=False)
            status, category = "success", "success"
        except OperationTimeout as exc:
            category, executed = "timeout", exc.started
            error_type, error = type(exc).__name__, str(exc)
        except CapacityExceeded as exc:
            category, executed = "capacity", False
            error_type, error = type(exc).__name__, str(exc)
        except ValidationError as exc:
            error_type, error = "validation_error", str(exc)
        except Exception as exc:
            error_type, error = type(exc).__name__, str(exc)

        report = {
            "tool": name, "arguments": arguments, "status": status,
            "result": result if status == "success" else None,
            "error": error, "error_type": error_type,
            "latency_ms": (time.perf_counter() - start) * 1000,
            "category": category, "executed": executed,
        }
        if record:
            with self._lock:
                self.history.append(report)
        return report

    def get_stats(self):
        """Preserve the original all-request metrics and report invocation counts."""
        with self._lock:
            history = tuple(self.history)
        total = len(history)
        successful = sum(entry["status"] == "success" for entry in history)
        executed = sum(entry["executed"] for entry in history)
        latency = sum(entry["latency_ms"] for entry in history)
        return {
            "total_calls": total, "successful_calls": successful,
            "failed_calls": total - successful, "success_rate": successful / total if total else 0.0,
            "average_latency_ms": latency / total if total else 0.0, "total_latency_ms": latency,
            "executed_calls": executed, "rejected_calls": total - executed,
        }

    def clear_history(self):
        with self._lock:
            self.history.clear()

    def close(self, *, wait: bool = True):
        """Close the internally owned timeout pool, if it was created."""
        with self._lock:
            runner = self._runner if self._owns_runner else None
            if runner is not None:
                self._runner = None
                self._owns_runner = False
        if runner is not None:
            runner.close(wait=wait)
