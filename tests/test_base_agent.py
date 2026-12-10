
import json

import pytest

from evalarena.agents.base_agent import BaseAgent

from evalarena.agents.agent_tools import (
    get_model_metrics,
    check_overfitting,
    recommend_optimization,
)


class FakeLLM:

    def __init__(self, responses):
        self.responses = iter(responses)

    def __call__(self, prompt):
        response = next(self.responses)

        if isinstance(response, str):
            return response

        return json.dumps(response)


def finish_action(answer="Task completed."):

    return {
        "action": "finish",
        "answer": answer,
    }


def tool_action(name, arguments=None):

    return {
        "action": "tool",
        "tool": name,
        "arguments": arguments or {},
    }


def test_agent_creation():

    agent = BaseAgent(
        llm=lambda prompt: "{}"
    )

    assert agent.max_steps == 10
    assert agent.tools == {}


def test_invalid_llm():

    with pytest.raises(ValueError):
        BaseAgent(llm=None)


@pytest.mark.parametrize(
    "steps", [0, -1, 1.5, True]
)
def test_invalid_max_steps(steps):

    with pytest.raises(ValueError):

        BaseAgent(
            llm=lambda prompt: "{}",
            max_steps=steps,
        )


def test_register_tool():

    agent = BaseAgent(
        llm=lambda prompt: "{}"
    )

    agent.register_tool(get_model_metrics)

    assert "get_model_metrics" in agent.tools


def test_duplicate_tool():

    agent = BaseAgent(
        llm=lambda prompt: "{}",
        tools=[get_model_metrics],
    )

    with pytest.raises(ValueError):
        agent.register_tool(get_model_metrics)


def test_invalid_tool():

    agent = BaseAgent(
        llm=lambda prompt: "{}"
    )

    with pytest.raises(ValueError):
        agent.register_tool("invalid")


def test_available_tools():

    agent = BaseAgent(
        llm=lambda prompt: "{}",
        tools=[get_model_metrics],
    )

    tools = agent.get_available_tools()

    assert len(tools) == 1
    assert tools[0]["name"] == "get_model_metrics"


def test_execute_tool():

    agent = BaseAgent(
        llm=lambda prompt: "{}",
        tools=[get_model_metrics],
    )

    result = agent.execute_tool(
        "get_model_metrics", {}
    )

    assert result["model"] == "RandomForest"


def test_unknown_tool():

    agent = BaseAgent(
        llm=lambda prompt: "{}"
    )

    with pytest.raises(ValueError):
        agent.execute_tool("unknown", {})


def test_invalid_tool_arguments():

    agent = BaseAgent(
        llm=lambda prompt: "{}",
        tools=[check_overfitting],
    )

    with pytest.raises(TypeError):

        agent.execute_tool(
            "check_overfitting", {}
        )


def test_parse_tool_action():

    agent = BaseAgent(
        llm=lambda prompt: "{}"
    )

    action = agent.parse_action(
        json.dumps(
            tool_action("get_model_metrics")
        )
    )

    assert action["action"] == "tool"


def test_parse_finish_action():

    agent = BaseAgent(
        llm=lambda prompt: "{}"
    )

    action = agent.parse_action(
        json.dumps(finish_action())
    )

    assert action["action"] == "finish"


@pytest.mark.parametrize(
    "response",
    [
        "Invalid JSON",
        "[]",
        "{}",
        '{"action":"unknown"}',
        '{"action":"finish","answer":""}',
        '{"action":"tool","tool":123}',
    ],
)
def test_invalid_actions(response):

    agent = BaseAgent(
        llm=lambda prompt: "{}"
    )

    with pytest.raises(ValueError):
        agent.parse_action(response)


def test_direct_answer():

    llm = FakeLLM([
        finish_action("Hello!")
    ])

    agent = BaseAgent(llm=llm)

    result = agent.run("Say hello")

    assert result["status"] == "completed"
    assert result["answer"] == "Hello!"
    assert result["steps"] == 1


def test_single_tool_execution():

    llm = FakeLLM([
        tool_action("get_model_metrics"),
        finish_action("Metrics retrieved."),
    ])

    agent = BaseAgent(
        llm=llm,
        tools=[get_model_metrics],
    )

    result = agent.run("Retrieve metrics")

    assert result["status"] == "completed"
    assert result["steps"] == 2
    assert len(result["history"]) == 1


def test_multiple_tool_execution():

    llm = FakeLLM([
        tool_action("get_model_metrics"),

        tool_action(
            "check_overfitting",
            {
                "training_accuracy": 0.98,
                "testing_accuracy": 0.82,
            },
        ),

        finish_action("Overfitting detected."),
    ])

    agent = BaseAgent(
        llm=llm,
        tools=[
            get_model_metrics,
            check_overfitting,
        ],
    )

    result = agent.run("Evaluate model")

    assert result["status"] == "completed"
    assert result["steps"] == 3

    assert (
        result["history"][1]["result"]["overfitting"]
        is True
    )


def test_max_steps():

    agent = BaseAgent(
        llm=lambda prompt: json.dumps(
            tool_action("get_model_metrics")
        ),
        tools=[get_model_metrics],
        max_steps=3,
    )

    result = agent.run("Evaluate model")

    assert result["status"] == "max_steps_reached"
    assert result["steps"] == 3


def test_recover_from_invalid_json():

    llm = FakeLLM([
        "Invalid JSON",
        finish_action("Recovered."),
    ])

    agent = BaseAgent(llm=llm)

    result = agent.run("Complete task")

    assert result["status"] == "completed"
    assert result["errors"] == 1


def test_recover_from_unknown_tool():

    llm = FakeLLM([
        tool_action("unknown_tool"),
        tool_action("get_model_metrics"),
        finish_action(),
    ])

    agent = BaseAgent(
        llm=llm,
        tools=[get_model_metrics],
    )

    result = agent.run("Get metrics")

    assert result["errors"] == 1
    assert result["status"] == "completed"


@pytest.mark.parametrize(
    "objective", ["", " ", None, 123]
)
def test_invalid_objective(objective):

    agent = BaseAgent(
        llm=lambda prompt: "{}"
    )

    with pytest.raises(ValueError):
        agent.run(objective)


def test_latency():

    agent = BaseAgent(
        llm=FakeLLM([finish_action()])
    )

    result = agent.run("Complete task")

    assert result["latency_ms"] >= 0


def test_overfitting_tool():

    result = check_overfitting(0.98, 0.82)

    assert result["overfitting"] is True


def test_no_overfitting():

    result = check_overfitting(0.90, 0.87)

    assert result["overfitting"] is False


def test_optimization_tool():

    result = recommend_optimization(120)

    assert result["priority"] == "High"


def test_history_passed_to_llm():

    prompts = []

    responses = iter([
        json.dumps(
            tool_action("get_model_metrics")
        ),
        json.dumps(finish_action()),
    ])

    def llm(prompt):
        prompts.append(prompt)
        return next(responses)

    agent = BaseAgent(
        llm=llm,
        tools=[get_model_metrics],
    )

    agent.run("Evaluate model")

    assert "RandomForest" in prompts[1]