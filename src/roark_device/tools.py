"""Tools that run on the device: a registry with JSON schemas, and the data-channel listener.

NOT YET LIVE. Roark-hosted agents cannot call device tools yet: the server-side
"device tool" type arrives in a later release. Until then you can register tools,
read their schemas (``roark-device tools``), and test them locally with
``ToolRegistry.dispatch``, but no agent will send a request during a call.

The protocol the listener speaks, on the call's existing ``chat`` data channel:

    agent → device  {"type": "tool_call_request", "id": "...", "name": "...", "arguments": {...}}
    device → agent  {"type": "tool_call_result", "id": "...", "result": "..."}
                    {"type": "tool_call_result", "id": "...", "error": "..."}

A result is text, capped at ``MAX_RESULT_CHARS``. A tool that raises or runs past
its timeout answers with ``error``, which the agent reads the same way it reads a
failed HTTP tool.

    device = RoarkDevice(...)

    @device.tool
    async def turn_on(entity_id: str, brightness: int = 100) -> str:
        '''Turn on a light.

        Args:
            entity_id: The Home Assistant entity, for example light.kitchen.
            brightness: Brightness from 0 to 100.
        '''
        ...
"""

from __future__ import annotations

import asyncio
import enum
import inspect
import json
import logging
import re
import types
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar, overload

logger = logging.getLogger(__name__)

# Whether Roark's agents send tool_call_request yet. Flips when the server side ships.
DEVICE_TOOLS_LIVE = False

TOOL_CALL_REQUEST = "tool_call_request"
TOOL_CALL_RESULT = "tool_call_result"
# The agent caps tool results at this many characters; anything longer is cut here.
MAX_RESULT_CHARS = 4000
DEFAULT_TIMEOUT_SECS = 10.0
# The server's ceiling on any tool's timeout.
MAX_TIMEOUT_SECS = 30.0

_NAME = re.compile(r"^[a-zA-Z0-9_-]{1,64}$")

ToolFunction = Callable[..., Any]
F = TypeVar("F", bound=ToolFunction)


class ToolDefinitionError(TypeError):
    """A function cannot be registered as a tool as written."""


@dataclass(frozen=True)
class Param:
    """Describes a parameter, for ``Annotated[int, Param("Brightness, 0 to 100")]``."""

    description: str | None = None
    enum: tuple[Any, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    function: ToolFunction
    timeout: float
    changes_data: bool

    def schema(self) -> dict[str, Any]:
        """The tool as the agent sees it: name, description and a JSON schema for its input."""
        return {
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "timeoutMs": int(self.timeout * 1000),
            "changesData": self.changes_data,
        }


class ToolRegistry:
    """The tools a device offers. ``RoarkDevice.tool`` registers into one of these."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    @overload
    def tool(self, function: F, /) -> F: ...

    @overload
    def tool(
        self,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECS,
        changes_data: bool = False,
    ) -> Callable[[F], F]: ...

    def tool(
        self,
        function: F | None = None,
        /,
        *,
        name: str | None = None,
        description: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECS,
        changes_data: bool = False,
    ) -> F | Callable[[F], F]:
        """Register a tool: bare (``@tool``) or with options (``@tool(timeout=5)``)."""

        def register(fn: F) -> F:
            self.add(
                fn, name=name, description=description, timeout=timeout, changes_data=changes_data
            )
            return fn

        return register(function) if function is not None else register

    def add(
        self,
        function: ToolFunction,
        *,
        name: str | None = None,
        description: str | None = None,
        timeout: float = DEFAULT_TIMEOUT_SECS,
        changes_data: bool = False,
    ) -> Tool:
        tool_name = name or function.__name__
        if not _NAME.match(tool_name):
            raise ToolDefinitionError(
                f"tool name {tool_name!r} must be 1 to 64 letters, digits, '_' or '-'"
            )
        if tool_name in self._tools:
            raise ToolDefinitionError(f"a tool named {tool_name!r} is already registered")
        if not 0 < timeout <= MAX_TIMEOUT_SECS:
            raise ToolDefinitionError(
                f"timeout must be above 0 and at most {MAX_TIMEOUT_SECS:.0f}s"
            )
        summary, param_docs = _parse_docstring(inspect.getdoc(function) or "")
        tool_description = description or summary
        if not tool_description:
            raise ToolDefinitionError(
                f"tool {tool_name!r} needs a description: a docstring or description=..."
            )
        tool = Tool(
            name=tool_name,
            description=tool_description,
            parameters=schema_of(function, param_docs),
            function=function,
            timeout=timeout,
            changes_data=changes_data,
        )
        self._tools[tool_name] = tool
        if not DEVICE_TOOLS_LIVE:
            logger.debug(
                "Registered device tool %r. Roark agents cannot call device tools yet; "
                "it can be exercised locally with ToolRegistry.dispatch.",
                tool_name,
            )
        return tool

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    async def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run one ``tool_call_request`` and return its ``tool_call_result``. Never raises."""
        call_id = request.get("id")
        reply: dict[str, Any] = {"type": TOOL_CALL_RESULT, "id": call_id}
        name = request.get("name")
        tool = self._tools.get(name) if isinstance(name, str) else None
        if tool is None:
            reply["error"] = f"No device tool named {name!r}."
            return reply
        arguments = request.get("arguments") or {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                reply["error"] = "The tool's arguments were not valid JSON."
                return reply
        if not isinstance(arguments, dict):
            reply["error"] = "The tool's arguments must be an object."
            return reply
        try:
            bound = inspect.signature(tool.function).bind(**arguments)
        except TypeError as e:
            reply["error"] = f"Invalid arguments for {tool.name}: {e}"
            return reply
        try:
            result = await asyncio.wait_for(_call(tool.function, bound), timeout=tool.timeout)
        except TimeoutError:
            reply["error"] = f"{tool.name} did not finish within {tool.timeout:g}s."
            return reply
        except Exception as e:
            logger.exception("Device tool %s failed", tool.name)
            reply["error"] = f"{tool.name} failed: {type(e).__name__}: {e}"[:MAX_RESULT_CHARS]
            return reply
        reply["result"] = _result_text(result)
        return reply


async def _call(function: ToolFunction, bound: inspect.BoundArguments) -> Any:
    if inspect.iscoroutinefunction(function):
        return await function(*bound.args, **bound.kwargs)
    # A blocking tool (a requests call, a GPIO read) runs off the event loop so audio keeps flowing.
    result = await asyncio.to_thread(function, *bound.args, **bound.kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def _result_text(result: Any) -> str:
    if result is None:
        text = "Done."
    elif isinstance(result, str):
        text = result
    else:
        try:
            text = json.dumps(result, default=str)
        except (TypeError, ValueError):
            text = str(result)
    return text[:MAX_RESULT_CHARS]


class ToolCallListener:
    """Answers tool_call_request messages from the agent on the call's data channel.

    Scaffolding until device tools are live on Roark's side: attached to every call,
    it does nothing until a request arrives.
    """

    def __init__(self, registry: ToolRegistry, send: Callable[[dict[str, Any]], None]) -> None:
        self._registry = registry
        self._send = send
        self._running: set[asyncio.Task[None]] = set()

    def handles(self, message: Any) -> bool:
        return isinstance(message, dict) and message.get("type") == TOOL_CALL_REQUEST

    def on_message(self, message: Any) -> bool:
        """Start answering a request. Returns whether the message was one."""
        if not self.handles(message):
            return False
        task = asyncio.create_task(self._answer(message))
        self._running.add(task)
        task.add_done_callback(self._running.discard)
        return True

    async def _answer(self, request: dict[str, Any]) -> None:
        reply = await self._registry.dispatch(request)
        try:
            self._send(reply)
        except Exception as e:
            logger.warning("Could not send the result of tool call %s: %s", request.get("id"), e)

    async def close(self) -> None:
        for task in list(self._running):
            task.cancel()
        for task in list(self._running):
            try:
                await task
            except BaseException:
                pass


# --- JSON schema from a signature -------------------------------------------------------------


def schema_of(function: ToolFunction, param_docs: dict[str, str] | None = None) -> dict[str, Any]:
    """The JSON schema (draft 2020-12 subset) of a function's parameters."""
    docs = param_docs or {}
    try:
        hints = typing.get_type_hints(function, include_extras=True)
    except Exception as e:
        raise ToolDefinitionError(f"cannot read the type hints of {function.__name__}: {e}") from e
    properties: dict[str, Any] = {}
    required: list[str] = []
    for param in inspect.signature(function).parameters.values():
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            raise ToolDefinitionError(
                f"{function.__name__}: *args and **kwargs cannot be described to the agent"
            )
        if param.kind is param.POSITIONAL_ONLY:
            raise ToolDefinitionError(
                f"{function.__name__}: positional-only parameters cannot be passed by name"
            )
        if param.name not in hints:
            raise ToolDefinitionError(
                f"{function.__name__}: parameter {param.name!r} needs a type annotation"
            )
        prop, optional = _schema_of_type(hints[param.name], f"{function.__name__}.{param.name}")
        if param.name in docs and "description" not in prop:
            prop["description"] = docs[param.name]
        if param.default is not param.empty:
            if _json_safe(param.default):
                prop["default"] = (
                    param.default.value if isinstance(param.default, enum.Enum) else param.default
                )
        elif not optional:
            required.append(param.name)
        properties[param.name] = prop
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    schema["additionalProperties"] = False
    return schema


def _json_safe(value: Any) -> bool:
    if isinstance(value, enum.Enum):
        value = value.value
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return False
    return True


_PRIMITIVES: dict[Any, str] = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _schema_of_type(annotation: Any, where: str) -> tuple[dict[str, Any], bool]:
    """The schema of one annotation, and whether it admits None."""
    schema: dict[str, Any]
    origin = typing.get_origin(annotation)
    args = typing.get_args(annotation)

    if origin is typing.Annotated:
        schema, optional = _schema_of_type(args[0], where)
        for meta in args[1:]:
            if isinstance(meta, str):
                schema["description"] = meta
            elif isinstance(meta, Param):
                if meta.description:
                    schema["description"] = meta.description
                if meta.enum is not None:
                    schema["enum"] = list(meta.enum)
                if meta.minimum is not None:
                    schema["minimum"] = meta.minimum
                if meta.maximum is not None:
                    schema["maximum"] = meta.maximum
        return schema, optional

    if origin in (typing.Union, types.UnionType):
        members = [a for a in args if a is not type(None)]
        optional = len(members) != len(args)
        if len(members) == 1:
            schema, _ = _schema_of_type(members[0], where)
            return schema, optional
        return {"anyOf": [_schema_of_type(m, where)[0] for m in members]}, optional

    if annotation in _PRIMITIVES:
        return {"type": _PRIMITIVES[annotation]}, False

    if origin is typing.Literal:
        values = list(args)
        schema = {"enum": values}
        kinds = {_PRIMITIVES.get(type(v)) for v in values}
        if len(kinds) == 1 and None not in kinds:
            schema["type"] = kinds.pop()
        return schema, False

    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        values = [member.value for member in annotation]
        schema = {"enum": values}
        kinds = {_PRIMITIVES.get(type(v)) for v in values}
        if len(kinds) == 1 and None not in kinds:
            schema["type"] = kinds.pop()
        return schema, False

    if annotation is list or origin is list:
        schema = {"type": "array"}
        if args:
            schema["items"] = _schema_of_type(args[0], where)[0]
        return schema, False

    if annotation is dict or origin is dict:
        schema = {"type": "object"}
        if len(args) == 2 and args[1] is not Any:
            schema["additionalProperties"] = _schema_of_type(args[1], where)[0]
        return schema, False

    if annotation is Any:
        return {}, False

    raise ToolDefinitionError(
        f"{where}: {annotation!r} has no JSON schema; use str, int, float, bool, "
        "list, dict, Literal, an Enum, or Optional of one"
    )


_SECTION = re.compile(r"^(Args|Arguments|Parameters|Params|Returns|Raises|Yields|Examples?):\s*$")
_ARG = re.compile(r"^\s*(\*{0,2}\w+)\s*(?:\([^)]*\))?\s*:\s*(.*)$")


def _parse_docstring(doc: str) -> tuple[str, dict[str, str]]:
    """The summary (everything before the first section) and Google-style ``Args:`` entries."""
    summary: list[str] = []
    params: dict[str, str] = {}
    section: str | None = None
    current: str | None = None
    arg_indent = 0
    for line in doc.splitlines():
        heading = _SECTION.match(line.strip())
        if heading:
            section = heading.group(1)
            current = None
            continue
        if section is None:
            summary.append(line)
        elif section in ("Args", "Arguments", "Parameters", "Params"):
            match = _ARG.match(line)
            indent = len(line) - len(line.lstrip())
            if match and (current is None or indent <= arg_indent):
                current = match.group(1).lstrip("*")
                arg_indent = indent
                params[current] = match.group(2).strip()
            elif current and line.strip():
                params[current] = f"{params[current]} {line.strip()}".strip()
    text = "\n".join(summary).strip()
    # Paragraphs keep their break; lines inside one join with a space.
    paragraphs = [" ".join(p.split()) for p in re.split(r"\n\s*\n", text) if p.strip()]
    return "\n\n".join(paragraphs), params
