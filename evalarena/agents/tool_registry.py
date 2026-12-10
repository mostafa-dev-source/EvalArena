
import inspect

from dataclasses import dataclass
from typing import Callable

from pydantic import BaseModel


@dataclass(frozen=True)
class ToolDefinition:
    """
    Store everything needed to describe,
    validate and execute a tool.
    """

    name: str
    function: Callable
    description: str
    argument_schema: type[BaseModel]


class ToolRegistry:

    def __init__(self):

        self._tools = {}

    def register(
        self,
        function,
        argument_schema,
        name=None,
        description=None,
    ):

        if not callable(function):
            raise ValueError("Tool must be callable.")

        if (
            not isinstance(argument_schema, type)
            or not issubclass(
                argument_schema, BaseModel
            )
        ):
            raise ValueError("Invalid argument schema.")

        tool_name = (
            function.__name__
            if name is None
            else name
        )

        if (
            not isinstance(tool_name, str)
            or not tool_name.strip()
        ):
            raise ValueError("Invalid tool name.")

        if tool_name in self._tools:
            raise ValueError(
                f"Tool already registered: {tool_name}"
            )

        # Ensure schema fields match the function
        # signature before registering the tool.
        signature = inspect.signature(function)

        fields = {
            field: None
            for field in argument_schema.model_fields
        }

        signature.bind(**fields)

        tool = ToolDefinition(
            name=tool_name,
            function=function,
            description=(
                description
                or inspect.getdoc(function)
                or tool_name
            ),
            argument_schema=argument_schema,
        )

        self._tools[tool_name] = tool

        return tool

    def get(self, name):

        if name not in self._tools:
            raise ValueError(
                f"Unknown tool: {name}"
            )

        return self._tools[name]

    def exists(self, name):

        return name in self._tools

    def remove(self, name):

        self.get(name)

        del self._tools[name]

    def list_tools(self):

        return list(self._tools)

    def count(self):

        return len(self._tools)

    def get_tool_schemas(self):
        """
        Generate LLM-compatible tool definitions
        automatically from Pydantic schemas.

        No need to manually write a JSON schema
        every time a new tool is registered.
        """

        return [
            {
                "type": "function",

                "function": {
                    "name": tool.name,

                    "description": tool.description,

                    "parameters": (
                        tool.argument_schema
                        .model_json_schema()
                    ),
                },
            }

            for tool in self._tools.values()
        ]
