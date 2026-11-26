
import json
import time

from pydantic import ValidationError


class ToolExecutor:

    def __init__(self, registry):

        self.registry = registry
        self.history = []

    def execute(self, name, arguments):
        """
        Validate and execute a registered tool.

        Always return a structured execution
        result, even when the tool fails.
        """

        start = time.perf_counter()

        result = None
        error = None
        error_type = None
        status = "failed"

        try:

            # Reject tools that are not registered.
            tool = self.registry.get(name)

            if not isinstance(arguments, dict):
                raise ValueError(
                    "Arguments must be a dictionary."
                )

            # Validate types, required arguments,
            # ranges and unexpected fields.
            validated = (
                tool.argument_schema.model_validate(
                    arguments
                )
            )

            # Convert validated Pydantic data
            # into Python keyword arguments.
            validated_arguments = (
                validated.model_dump()
            )

            # Execute only the registered function.
            result = tool.function(
                **validated_arguments
            )

            # Ensure the result can be sent back
            # to the LLM as valid JSON.
            json.dumps(result, allow_nan=False)

            status = "success"

        except ValidationError as exc:

            error_type = "validation_error"

            error = str(exc)

        except Exception as exc:

            error_type = type(exc).__name__

            error = str(exc)

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        report = {
            "tool": name,
            "arguments": arguments,
            "status": status,
            "result": (
                result if status == "success"
                else None
            ),
            "error": error,
            "error_type": error_type,
            "latency_ms": latency_ms,
        }

        self.history.append(report)

        return report

    def get_stats(self):
        """
        Measure overall tool execution reliability.
        """

        total = len(self.history)

        successful = sum(
            entry["status"] == "success"
            for entry in self.history
        )

        failed = total - successful

        total_latency = sum(
            entry["latency_ms"]
            for entry in self.history
        )

        return {
            "total_calls": total,

            "successful_calls": successful,

            "failed_calls": failed,

            "success_rate": (
                successful / total
                if total else 0.0
            ),

            "average_latency_ms": (
                total_latency / total
                if total else 0.0
            ),

            "total_latency_ms": total_latency,
        }

    def clear_history(self):

        self.history.clear()
