"""Tools that run on the device: a registry with JSON schemas, and the data-channel dispatcher.

A Roark-hosted agent with device tools sends each call to the device on the call's
``chat`` data channel and waits for the answer:

    agent → device  {"type": "tool_call_request", "id": "...", "name": "...", "arguments": {...}}
    device → agent  {"type": "tool_call_result", "id": "...", "result": "..."}
                    {"type": "tool_call_result", "id": "...", "error": "..."}

Every request gets exactly one answer. An unknown tool, arguments that do not fit
the tool's schema, a handler that raises and a handler that runs out of time all
answer with ``error``, which the agent reads the way it reads a failed HTTP tool.
A result is text, capped at ``MAX_RESULT_CHARS``.

The agent only calls tools it was configured with. ``roark-device tools`` prints
each registered tool as the agent config's ``{"type": "device", ...}`` entry, to
add to the agent in Roark. A tool's name, schema and timeout must match on both sides.

    device = RoarkDevice(...)

    @device.tool(changes_data=True, timeout=5)
    async def turn_on(entity_id: str) -> str:
        '''Turn on a light.

        Args:
            entity_id: The Home Assistant entity, for example light.kitchen.
        '''
        ...
"""

from __future__ import annotations

import asyncio
import enum
import inspect
import json
import logging
import math
import re
import time
import types
import typing
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, TypeVar, overload

logger = logging.getLogger(__name__)

# Roark's agents send tool_call_request to devices (agent runtime, device sessions only).
DEVICE_TOOLS_LIVE = True

TOOL_CALL_REQUEST = "tool_call_request"
TOOL_CALL_RESULT = "tool_call_result"
# The agent reads at most this many characters of a result; longer ones are cut here.
MAX_RESULT_CHARS = 4000
# The agent keeps at most this much of an error.
MAX_ERROR_CHARS = 500
# An agent takes at most this many device tools, so a device offers no more.
MAX_DEVICE_TOOLS = 16
# With session tools (RoarkDevice(session_tools=True)) the device sends its tools with each call
# instead of having them configured on the agent, and may offer this many.
MAX_SESSION_TOOLS = 64
# The most a call's tools may take, as UTF-8 JSON.
MAX_SESSION_TOOLS_BYTES = 65536
# Names Roark keeps for its own tools; a session tool may not take one (nor start with handoff_to_).
RESERVED_TOOL_NAMES = frozenset(
    {
        "end_call",
        "silence",
        "dtmf",
        "verbatim",
        "hold",
        "check_texts",
        "end_chat",
        "stay_silent",
        "transition_node",
        "search_knowledge",
    }
)
RESERVED_TOOL_PREFIX = "handoff_to_"
DEFAULT_TIMEOUT_SECS = 10.0
# The agent's bounds on a device tool's timeoutMs.
MIN_TIMEOUT_SECS = 1.0
MAX_TIMEOUT_SECS = 30.0
MAX_DESCRIPTION_CHARS = 1024
# The device gives up this much before the agent would, so its error arrives while the
# agent is still waiting for it rather than after the agent has reported a timeout.
REPLY_MARGIN_SECS = 0.25

_NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}")  # always fullmatch: "$" would let "lamp\n" through

ToolFunction = Callable[..., Any]
F = TypeVar("F", bound=ToolFunction)

# Tool calls still running after their call ended or their reply was sent, kept so they finish.
_DETACHED: set[asyncio.Task[Any]] = set()


class ToolDefinitionError(TypeError):
    """A function cannot be registered as a tool as written."""


@dataclass(frozen=True)
class Param:
    """Describes a parameter: ``Annotated[int, Param("Brightness, 0 to 100", minimum=0)]``."""

    description: str | None = None
    enum: tuple[Any, ...] | None = None
    minimum: float | None = None
    maximum: float | None = None
    pattern: str | None = None
    min_length: int | None = None
    max_length: int | None = None


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    # The JSON schema of the arguments: {"type": "object", "properties": ..., "required": ...}.
    parameters: dict[str, Any]
    function: ToolFunction
    timeout: float
    changes_data: bool

    @property
    def properties(self) -> dict[str, Any]:
        return dict(self.parameters.get("properties") or {})

    @property
    def required(self) -> list[str]:
        return list(self.parameters.get("required") or [])

    def schema(self) -> dict[str, Any]:
        """The tool as the agent config's device entry (``llm.tools``)."""
        entry: dict[str, Any] = {
            "type": "device",
            "name": self.name,
            "description": self.description,
            "parameters": self.properties,
            "required": self.required,
            "timeoutMs": round(self.timeout * 1000),
            "changesData": self.changes_data,
        }
        return entry

    def session_entry(self) -> dict[str, Any]:
        """The tool as sent with a call (session tools): ``parameters`` is the full JSON Schema.

        A description past ``MAX_DESCRIPTION_CHARS`` (a ``Tool`` built directly, not through
        ``ToolRegistry.tool``) is cut, with a warning: Roark refuses the whole call otherwise.
        """
        description = self.description
        if _js_length(description) > MAX_DESCRIPTION_CHARS:
            logger.warning(
                "Tool %r: the description is %d characters; Roark takes %d, so the end is cut off",
                self.name,
                _js_length(description),
                MAX_DESCRIPTION_CHARS,
            )
            description = _js_cut(description, MAX_DESCRIPTION_CHARS)
        # The registry refuses a timeout out of range, but a Tool built directly is not checked.
        given: Any = self.timeout
        numeric = isinstance(given, int | float) and not isinstance(given, bool)
        if numeric and math.isfinite(given):
            timeout = min(max(self.timeout, MIN_TIMEOUT_SECS), MAX_TIMEOUT_SECS)
        else:
            timeout = DEFAULT_TIMEOUT_SECS  # NaN, infinite, a bool or not a number: the default
        if not numeric or timeout != given:
            logger.warning(
                "Tool %r: a timeout of %r s is out of Roark's range; sending %g s",
                self.name,
                given,
                timeout,
            )
        return {
            "name": self.name,
            "description": description,
            "parameters": self.parameters,
            "changesData": self.changes_data,
            "timeoutMs": round(timeout * 1000),
        }


class ToolRegistry:
    """The tools a device offers. ``RoarkDevice.tool`` registers into one of these.

    ``defaults`` (a device's built-in tools) answers a call for a name this registry
    does not have; a tool registered here always wins over a default of the same name.
    """

    def __init__(
        self, *, defaults: ToolRegistry | None = None, max_tools: int = MAX_DEVICE_TOOLS
    ) -> None:
        self._tools: dict[str, Tool] = {}
        self.defaults = defaults
        # MAX_DEVICE_TOOLS for tools configured on the agent; MAX_SESSION_TOOLS with session tools.
        self.max_tools = max_tools

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    @property
    def tools(self) -> list[Tool]:
        return list(self._tools.values())

    def resolve(self, name: str) -> Tool | None:
        """The tool that answers a call for ``name``: this registry's own, else a default."""
        tool = self._tools.get(name)
        if tool is None and self.defaults is not None:
            tool = self.defaults.resolve(name)
        return tool

    def is_default(self, name: str) -> bool:
        """Whether a call for ``name`` is answered by a default rather than an own tool."""
        return (
            name not in self._tools and self.defaults is not None and self.resolve(name) is not None
        )

    @property
    def default_tools(self) -> list[Tool]:
        """The defaults that still answer: those no own tool overrides."""
        if self.defaults is None:
            return []
        return [t for t in self.defaults.tools if t.name not in self._tools]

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
        if not _NAME.fullmatch(tool_name):
            raise ToolDefinitionError(
                f"tool name {tool_name!r} must be 1 to 64 letters, digits, '_' or '-'"
            )
        if not MIN_TIMEOUT_SECS <= timeout <= MAX_TIMEOUT_SECS:
            raise ToolDefinitionError(
                f"{tool_name}: timeout must be {MIN_TIMEOUT_SECS:g} to {MAX_TIMEOUT_SECS:g} "
                "seconds, the agent's bounds"
            )
        summary, param_docs = _parse_docstring(inspect.getdoc(function) or "")
        tool_description = description or summary
        if not tool_description:
            raise ToolDefinitionError(
                f"tool {tool_name!r} needs a description: a docstring or description=..."
            )
        if _js_length(tool_description) > MAX_DESCRIPTION_CHARS:
            raise ToolDefinitionError(
                f"{tool_name}: the description is {len(tool_description)} characters; "
                f"the agent takes at most {MAX_DESCRIPTION_CHARS}"
            )
        return self.include(
            Tool(
                name=tool_name,
                description=tool_description,
                parameters=schema_of(function, param_docs),
                function=function,
                timeout=timeout,
                changes_data=changes_data,
            )
        )

    def include(self, tool: Tool) -> Tool:
        """Add an already-built tool (from another registry, say)."""
        if tool.name in self._tools:
            raise ToolDefinitionError(f"a tool named {tool.name!r} is already registered")
        if len(self._tools) >= self.max_tools:
            more = (
                ""
                if self.max_tools >= MAX_SESSION_TOOLS
                else f" (up to {MAX_SESSION_TOOLS} with session tools: --session-tools, "
                "session_tools = true in roark-device.toml, or RoarkDevice(session_tools=True))"
            )
            raise ToolDefinitionError(
                f"cannot add {tool.name!r}: a device offers at most {self.max_tools} tools{more}"
                f", and {len(self._tools)} are registered "
                f"({', '.join(self._tools)})"
            )
        self._tools[tool.name] = tool
        return tool

    def extend(self, tools: Iterable[Tool]) -> None:
        for tool in tools:
            self.include(tool)

    def schemas(self) -> list[dict[str, Any]]:
        """Every tool as the agent config's device entry."""
        return [tool.schema() for tool in self._tools.values()]

    def session_entries(self) -> list[dict[str, Any]]:
        """What a call sends with session tools: this registry's tools, then the defaults
        none of them overrides (the built-ins), within Roark's limits.

        Roark refuses the whole call for one bad entry, so an entry it would refuse is
        left out with a warning instead: a name that is not 1-64 of ``[a-zA-Z0-9_-]`` or
        is one of Roark's own (``RESERVED_TOOL_NAMES``, ``handoff_to_...``), an empty
        description, and every tool past ``MAX_SESSION_TOOLS`` or past
        ``MAX_SESSION_TOOLS_BYTES`` of JSON.
        """
        entries: list[dict[str, Any]] = []
        size = 2  # the list's brackets
        for tool in [*self._tools.values(), *self.default_tools]:
            problem = _session_name_problem(tool.name) or (
                "it has no description" if not tool.description.strip() else None
            )
            if problem:
                logger.warning("Tool %r is left out of the call: %s", tool.name, problem)
                continue
            if len(entries) == MAX_SESSION_TOOLS:
                logger.warning(
                    "Tool %r is left out of the call: a call takes at most %d tools",
                    tool.name,
                    MAX_SESSION_TOOLS,
                )
                continue
            entry = tool.session_entry()
            try:
                cost = _json_bytes(entry) + (1 if entries else 0)  # and the comma before it
            except (ValueError, TypeError, UnicodeEncodeError) as e:
                # NaN, Infinity or a set (not JSON), a lone surrogate (not UTF-8): unsendable.
                logger.warning(
                    "Tool %r is left out of the call: it is not valid JSON (%s)", tool.name, e
                )
                continue
            if size + cost > MAX_SESSION_TOOLS_BYTES:
                logger.warning(
                    "Tool %r is left out of the call: the tools would pass %d bytes",
                    tool.name,
                    MAX_SESSION_TOOLS_BYTES,
                )
                continue
            entries.append(entry)
            size += cost
        return entries

    async def dispatch(self, request: dict[str, Any]) -> dict[str, Any]:
        """Run one ``tool_call_request`` and return its ``tool_call_result``. Never raises."""
        call_id = request.get("id")
        name = request.get("name")
        tool = self.resolve(name) if isinstance(name, str) else None
        if tool is None:
            known = ", ".join([*self._tools, *(t.name for t in self.default_tools)]) or "none"
            return _error(call_id, f"This device has no tool named {name!r} (it has: {known}).")
        arguments = request.get("arguments")
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except ValueError:
                return _error(call_id, f"{tool.name}: the arguments were not valid JSON.")
        if not isinstance(arguments, dict):
            return _error(call_id, f"{tool.name}: the arguments must be an object.")
        problem = validate(arguments, tool.parameters)
        if problem:
            return _error(call_id, f"{tool.name}: invalid arguments: {problem}")
        # A null for an optional argument means "use the default".
        required = set(tool.required)
        arguments = {k: v for k, v in arguments.items() if v is not None or k in required}
        try:
            bound = inspect.signature(tool.function).bind(**arguments)
        except TypeError as e:
            return _error(call_id, f"{tool.name}: invalid arguments: {e}")
        budget = max(0.1, tool.timeout - REPLY_MARGIN_SECS)
        task = asyncio.ensure_future(_call(tool.function, bound))
        try:
            # A tool that changes something is never cancelled halfway: on a timeout it
            # keeps running to the end, and the agent is told it did not answer in time.
            result = await asyncio.wait_for(
                asyncio.shield(task) if tool.changes_data else task, timeout=budget
            )
        except TimeoutError:
            if tool.changes_data and not task.done():
                _detach(task)
            return _error(call_id, f"{tool.name} did not finish within {tool.timeout:g}s.")
        except Exception as e:
            logger.warning("Device tool %s failed: %s: %s", tool.name, type(e).__name__, e)
            return _error(call_id, f"{tool.name} failed: {_reason(e)}")
        return {"type": TOOL_CALL_RESULT, "id": call_id, "result": _result_text(result)}


def _error(call_id: Any, message: str) -> dict[str, Any]:
    return {"type": TOOL_CALL_RESULT, "id": call_id, "error": message[:MAX_ERROR_CHARS]}


def _reason(error: BaseException) -> str:
    text = str(error).strip()
    return text if text else type(error).__name__


def _detach(task: asyncio.Task[Any]) -> None:
    _DETACHED.add(task)

    def done(t: asyncio.Task[Any]) -> None:
        _DETACHED.discard(t)
        if not t.cancelled() and t.exception() is not None:
            logger.warning("A device tool failed after its call gave up: %s", t.exception())

    task.add_done_callback(done)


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
            text = json.dumps(result, default=str, ensure_ascii=False)
        except (TypeError, ValueError):
            text = str(result)
    return text[:MAX_RESULT_CHARS]


class ToolCallListener:
    """Answers the agent's tool_call_request messages on one call's data channel.

    Each request runs as its own task, so a slow tool never holds up the call's
    audio or another tool. When the call ends, read-only tools still running are
    cancelled, and tools that change something are left to finish.
    """

    def __init__(self, registry: ToolRegistry, send: Callable[[dict[str, Any]], None]) -> None:
        self._registry = registry
        self._send = send
        self._running: dict[asyncio.Task[None], bool] = {}
        self._closed = False

    def handles(self, message: Any) -> bool:
        return isinstance(message, dict) and message.get("type") == TOOL_CALL_REQUEST

    def on_message(self, message: Any) -> bool:
        """Start answering a request. Returns whether the message was one."""
        if not self.handles(message):
            return False
        name = message.get("name")
        tool = self._registry.resolve(name) if isinstance(name, str) else None
        logger.info("Agent called device tool %s (call %s)", name, message.get("id"))
        task = asyncio.create_task(self._answer(message))
        self._running[task] = bool(tool and tool.changes_data)
        task.add_done_callback(lambda t: self._running.pop(t, None))
        return True

    async def _answer(self, request: dict[str, Any]) -> None:
        started = time.monotonic()
        reply = await self._registry.dispatch(request)
        took_ms = round((time.monotonic() - started) * 1000)
        if self._closed:
            return
        name = request.get("name")
        kind = (
            "Built-in device tool"
            if isinstance(name, str) and self._registry.is_default(name)
            else "Device tool"
        )
        if "error" in reply:
            logger.info(
                "%s %s answered an error after %d ms (call %s): %s",
                kind,
                request.get("name"),
                took_ms,
                request.get("id"),
                reply["error"],
            )
        else:
            logger.info(
                "%s %s answered after %d ms (call %s)",
                kind,
                request.get("name"),
                took_ms,
                request.get("id"),
            )
        try:
            self._send(reply)
        except Exception as e:
            logger.warning("Could not send the result of tool call %s: %s", request.get("id"), e)

    async def close(self) -> None:
        self._closed = True
        cancelled = []
        for task, changes_data in list(self._running.items()):
            if changes_data:
                _detach(task)
            else:
                task.cancel()
                cancelled.append(task)
        for task in cancelled:
            try:
                await task
            except BaseException:
                pass


# --- argument checks ---------------------------------------------------------------------------

_JSON_TYPES: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, int | float) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
    "null": lambda v: v is None,
}


def validate(value: Any, schema: dict[str, Any], where: str = "") -> str | None:
    """The first way ``value`` breaks ``schema`` (the subset this module writes), or None.

    The agent's arguments are untrusted input, so a tool only runs with arguments
    that fit its own schema.
    """
    label = where or "arguments"
    if "anyOf" in schema:
        if any(validate(value, option, where) is None for option in schema["anyOf"]):
            return None
        return f"{label} matches none of the allowed forms"
    kind = schema.get("type")
    if isinstance(kind, str) and kind in _JSON_TYPES and not _JSON_TYPES[kind](value):
        return f"{label} must be {'an' if kind[0] in 'aeiou' else 'a'} {kind}"
    if "enum" in schema and value not in schema["enum"]:
        return f"{label} must be one of {', '.join(json.dumps(v) for v in schema['enum'])}"
    if isinstance(value, int | float) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            return f"{label} must be at least {schema['minimum']:g}"
        if "maximum" in schema and value > schema["maximum"]:
            return f"{label} must be at most {schema['maximum']:g}"
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            return f"{label} must be at least {schema['minLength']} characters"
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            return f"{label} must be at most {schema['maxLength']} characters"
        if "pattern" in schema and not re.search(schema["pattern"], value):
            return f"{label} is not in the expected form ({schema['pattern']})"
    if isinstance(value, list) and isinstance(schema.get("items"), dict):
        for i, item in enumerate(value):
            problem = validate(item, schema["items"], f"{label}[{i}]")
            if problem:
                return problem
    if isinstance(value, dict) and kind == "object":
        properties = schema.get("properties")
        if isinstance(properties, dict):
            for key in schema.get("required") or []:
                if key not in value:
                    return f"{_join(where, key)} is required"
            required = set(schema.get("required") or [])
            for key, item in value.items():
                if item is None and key not in required:
                    continue  # an optional argument sent as null: left at its default
                if key in properties:
                    problem = validate(item, properties[key], _join(where, key))
                    if problem:
                        return problem
                elif schema.get("additionalProperties") is False:
                    return f"{_join(where, key)} is not an argument of this tool"
        extra = schema.get("additionalProperties")
        if isinstance(extra, dict):
            for key, item in value.items():
                problem = validate(item, extra, _join(where, key))
                if problem:
                    return problem
    return None


def _join(where: str, key: str) -> str:
    return f"{where}.{key}" if where else key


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
            # A None default says nothing the agent can use ("null means leave it out").
            if param.default is not None and _json_safe(param.default):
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
                if meta.pattern is not None:
                    schema["pattern"] = meta.pattern
                if meta.min_length is not None:
                    schema["minLength"] = meta.min_length
                if meta.max_length is not None:
                    schema["maxLength"] = meta.max_length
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


def _session_name_problem(name: str) -> str | None:
    if not _NAME.fullmatch(name):
        return "a name is 1 to 64 letters, digits, _ or -"
    if name in RESERVED_TOOL_NAMES or name.startswith(RESERVED_TOOL_PREFIX):
        return "Roark keeps that name for its own tools"
    return None


def _js_length(text: str) -> int:
    """The length Roark measures (JavaScript's: UTF-16 code units)."""
    return len(text.encode("utf-16-le", errors="surrogatepass")) // 2


def _js_cut(text: str, limit: int) -> str:
    """``text`` cut to ``limit`` UTF-16 code units, never inside a character."""
    out: list[str] = []
    used = 0
    for ch in text:
        width = 2 if ord(ch) > 0xFFFF else 1
        if used + width > limit:
            break
        out.append(ch)
        used += width
    return "".join(out)


def _json_bytes(value: Any) -> int:
    """Its size as Roark measures it: UTF-8 of JavaScript's ``JSON.stringify`` (no spaces)."""
    # Floats from 1e16 to 1e21 print a few bytes shorter here than in JavaScript;
    # schemas don't carry them.
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return len(text.encode("utf-8"))
