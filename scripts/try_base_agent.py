
import json

from evalarena.agents.base_agent import BaseAgent

from evalarena.agents.agent_tools import (
    get_model_metrics,
    check_overfitting,
    recommend_optimization,
)


MODEL_NAME = "qwen2.5:3b"

DEBUG = True


EVALUATION_TOOLS = (
    get_model_metrics,
    check_overfitting,
    recommend_optimization,
)


class ModelEvaluationAgent(BaseAgent):
    def choose_action(self, objective, history):
        results = {
            entry["tool"]: entry["result"]
            for entry in history
            if entry["status"] == "success"
        }
        if "get_model_metrics" not in results:
            tool_arguments = {"get_model_metrics": {}}
        else:
            metrics = results["get_model_metrics"]
            tool_arguments = {}
            if "check_overfitting" not in results:
                tool_arguments["check_overfitting"] = {
                    "training_accuracy": metrics["training_accuracy"],
                    "testing_accuracy": metrics["testing_accuracy"],
                }
            if "recommend_optimization" not in results:
                tool_arguments["recommend_optimization"] = {
                    "latency_ms": metrics["inference_latency_ms"],
                }

        prompt = self.build_prompt(objective, history)
        action = self.parse_action(self.llm(prompt, tuple(tool_arguments)))
        if action["action"] == "finish":
            if tool_arguments:
                raise ValueError("Tools still required: " + ", ".join(tool_arguments))
            return action

        tool = action["tool"]
        if tool not in tool_arguments:
            raise ValueError(f"Tool is unavailable at this step: {tool}")
        action["arguments"] = tool_arguments[tool]
        return action


def ollama_llm(prompt, allowed_tools):
    """Constrain Ollama to the actions available at this step."""
    import ollama

    if allowed_tools:
        properties = {
            "action": {"type": "string", "enum": ["tool"]},
            "tool": {"type": "string", "enum": list(allowed_tools)},
            "arguments": {"type": "object", "additionalProperties": False},
        }
        instruction = (
            f"Choose one of these tools: {', '.join(allowed_tools)}. "
            "Return an empty arguments object. EvalArena supplies the arguments."
        )
    else:
        properties = {
            "action": {"type": "string", "enum": ["finish"]},
            "answer": {"type": "string", "minLength": 1},
        }
        instruction = (
            "All required tools have succeeded. Finish now. In the answer field, "
            "write a short report in complete sentences based on the tool results. "
            "Include the model name, training and test accuracy as percentages, "
            "the gap in percentage points, the overfitting assessment, inference "
            "latency, model size, optimization recommendation, and priority."
        )

    response = ollama.chat(

        model=MODEL_NAME,

        messages=[
            {
                "role": "system",
                "content": instruction,
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],

        format={
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },

        options={

            # Reduce randomness in agent decisions.
            "temperature": 0,

            # Limit generated tokens per decision.
            "num_predict": 512,

            # Improve reproducibility.
            # This does not guarantee identical outputs.
            "seed": 42,
        },

        # Keep the model loaded between agent steps
        # to avoid unnecessary model loading.
        keep_alive="10m",
    )

    content = response["message"]["content"]

    # Debugging is important because LLM decisions
    # can be incorrect even with structured output.
    if DEBUG:

        print("\n[DEBUG] Raw LLM response:")

        try:
            parsed = json.loads(content)

            print(
                json.dumps(
                    parsed,
                    indent=4,
                    ensure_ascii=False,
                )
            )

        except json.JSONDecodeError:
            print(content)

    return content


# ==========================================
# 1. PRINT EXECUTION HISTORY
# ==========================================

def print_execution_history(history):
    """
    Display every successful tool execution
    and every error encountered by the agent.
    """

    print("\n=== Agent Execution History ===")

    if not history:
        print("No tools were executed.")
        return

    for entry in history:

        print(f"\nStep {entry['step']}")

        if entry["status"] == "success":

            print("Status: SUCCESS")

            print(f"Tool: {entry['tool']}")

            print(
                "Arguments:",
                json.dumps(
                    entry["arguments"],
                    indent=4,
                ),
            )

            print(
                "Result:",
                json.dumps(
                    entry["result"],
                    indent=4,
                ),
            )

        else:

            print("Status: FAILED")

            print(f"Error: {entry['error']}")


# ==========================================
# 2. PRINT FINAL REPORT
# ==========================================

def print_final_report(result):
    """
    Summarize the agent's execution performance.
    """

    successful_calls = sum(
        entry["status"] == "success"
        for entry in result["history"]
    )

    total_attempts = len(result["history"])

    success_rate = (
        successful_calls / total_attempts
        if total_attempts
        else None
    )

    print("\n=== Final Report ===")

    print(f"Model: {MODEL_NAME}")

    print(f"Status: {result['status']}")

    print(f"Steps: {result['steps']}")

    print(f"Errors: {result['errors']}")

    print(f"Successful Tool Calls: {successful_calls}")

    if success_rate is not None:

        print(
            f"Execution History Success Rate: "
            f"{success_rate:.2%}"
        )

    else:
        print("Execution History Success Rate: N/A")

    print(
        f"Latency: "
        f"{result['latency_ms'] / 1000:.2f}s"
    )

    print("\n=== Agent Answer ===")

    if result["answer"] is not None:

        print(result["answer"])

    else:

        print(
            "The agent failed to produce "
            "a final answer."
        )

    # Check whether the agent executed all
    # tools required by this specific objective.

    required_tools = {tool.__name__ for tool in EVALUATION_TOOLS}

    executed_tools = {
        entry["tool"]
        for entry in result["history"]
        if entry["status"] == "success"
    }

    missing_tools = required_tools - executed_tools

    print("\n=== Task Verification ===")

    for tool in sorted(required_tools):

        status = (
            "PASSED"
            if tool in executed_tools
            else "MISSING"
        )

        print(f"{tool}: {status}")

    coverage = "FAILED" if missing_tools else "PASSED"
    print(f"\nRequired tool coverage: {coverage}")
    if missing_tools:
        print("Missing tools:", ", ".join(sorted(missing_tools)))

    answer_status = "PASSED" if result["answer"] else "MISSING"
    print(f"Final answer: {answer_status}")


# ==========================================
# 3. MAIN AGENT EXECUTION
# ==========================================

def main():

    print("=" * 50)
    print("       EvalArena AI Agent")
    print("=" * 50)

    print(f"\nLLM Model: {MODEL_NAME}")

    # Register only the functions that the
    # agent is authorized to execute.
    agent = ModelEvaluationAgent(

        llm=ollama_llm,

        tools=EVALUATION_TOOLS,

        # Prevent infinite agent execution loops.
        max_steps=10,
    )

    objective = (
        "Retrieve my model metrics, "
        "check whether the model is overfitting, "
        "recommend performance optimizations, "
        "and provide a final evaluation report."
    )

    print(f"\nObjective:\n{objective}")

    print("\nAvailable Tools:")

    for tool in agent.get_available_tools():

        print(
            f"- {tool['name']}"
            f"{tool['signature']}"
        )

    print("\nRunning agent...")

    # Start the agent loop.
    # The LLM selects actions dynamically.
    result = agent.run(objective)

    print_execution_history(result["history"])

    print_final_report(result)


# ==========================================
# 4. ENTRY POINT
# ==========================================

# Execute main only when running this script directly.
# Importing this file will not automatically run the agent.

if __name__ == "__main__":
    main()
