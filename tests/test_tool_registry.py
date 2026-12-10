
import pytest

from evalarena.agents.tool_registry import ToolRegistry

from evalarena.agents.tool_schemas import (
    EmptyArguments,
    OverfittingArguments,
)

from evalarena.agents.agent_tools import (
    get_model_metrics,
    check_overfitting,
)


def test_empty_registry():

    registry = ToolRegistry()

    assert registry.count() == 0


def test_register_tool():

    registry = ToolRegistry()

    registry.register(
        get_model_metrics,
        EmptyArguments,
    )

    assert registry.count() == 1


def test_get_tool():

    registry = ToolRegistry()

    registry.register(
        get_model_metrics,
        EmptyArguments,
    )

    tool = registry.get("get_model_metrics")

    assert tool.function == get_model_metrics


def test_tool_exists():

    registry = ToolRegistry()

    registry.register(
        get_model_metrics,
        EmptyArguments,
    )

    assert registry.exists("get_model_metrics")


def test_unknown_tool():

    registry = ToolRegistry()

    with pytest.raises(ValueError):
        registry.get("unknown")


def test_duplicate_registration():

    registry = ToolRegistry()

    registry.register(
        get_model_metrics,
        EmptyArguments,
    )

    with pytest.raises(ValueError):

        registry.register(
            get_model_metrics,
            EmptyArguments,
        )


def test_invalid_function():

    registry = ToolRegistry()

    with pytest.raises(ValueError):

        registry.register(
            None,
            EmptyArguments,
        )


def test_invalid_schema():

    registry = ToolRegistry()

    with pytest.raises(ValueError):

        registry.register(
            get_model_metrics,
            dict,
        )


def test_schema_signature_mismatch():

    registry = ToolRegistry()

    with pytest.raises(TypeError):

        registry.register(
            check_overfitting,
            EmptyArguments,
        )


def test_custom_tool_name():

    registry = ToolRegistry()

    registry.register(
        get_model_metrics,
        EmptyArguments,
        name="metrics",
    )

    assert registry.exists("metrics")


def test_remove_tool():

    registry = ToolRegistry()

    registry.register(
        get_model_metrics,
        EmptyArguments,
    )

    registry.remove("get_model_metrics")

    assert registry.count() == 0


def test_list_tools():

    registry = ToolRegistry()

    registry.register(
        get_model_metrics,
        EmptyArguments,
    )

    registry.register(
        check_overfitting,
        OverfittingArguments,
    )

    assert registry.list_tools() == [
        "get_model_metrics",
        "check_overfitting",
    ]


def test_generate_tool_schema():

    registry = ToolRegistry()

    registry.register(
        check_overfitting,
        OverfittingArguments,
    )

    schema = registry.get_tool_schemas()[0]

    assert schema["type"] == "function"

    function = schema["function"]

    assert function["name"] == "check_overfitting"

    properties = function["parameters"]["properties"]

    assert "training_accuracy" in properties

    assert "testing_accuracy" in properties

    assert properties["training_accuracy"]["minimum"] == 0

    assert properties["training_accuracy"]["maximum"] == 1


def test_custom_description():

    registry = ToolRegistry()

    registry.register(
        get_model_metrics,
        EmptyArguments,
        description="Retrieve evaluation metrics.",
    )

    tool = registry.get("get_model_metrics")

    assert tool.description == (
        "Retrieve evaluation metrics."
    )
