"""Adapter for LangGraph graphs.

Conventions (all optional except `messages`):
- state["messages"]: OpenAI-style dicts or LangChain message objects.
- state["usage"]: {"tokens_in", "tokens_out"} or a list of such dicts (summed).
  LangChain AI messages with `usage_metadata` are counted too.
- Tools should pass their output through `agentgate.adapters.apply_interceptor(config, ...)`
  so injection cases can plant payloads.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping
from typing import Any

from agentgate.adapters.base import (
    CONFIG_CASE_ID,
    CONFIG_INTERCEPTOR,
    CONFIG_REPEAT,
    interceptor_for,
)
from agentgate.models import Case, Message, ToolCall, Trajectory

_LC_ROLES = {"human": "user", "ai": "assistant", "tool": "tool", "system": "system"}


def _parse_args(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError):
        return {"_raw": raw}
    return parsed if isinstance(parsed, dict) else {"_raw": parsed}


def _dict_tool_calls(raw_calls: list[Any]) -> list[ToolCall]:
    calls = []
    for tc in raw_calls:
        fn = tc.get("function", tc)
        calls.append(
            ToolCall(
                name=fn["name"],
                args=_parse_args(fn.get("arguments", fn.get("args"))),
                id=tc.get("id"),
            )
        )
    return calls


def to_message(obj: Any) -> Message:
    """Convert an OpenAI-style dict or a LangChain message object to a Message."""
    if isinstance(obj, Mapping):
        return Message(
            role=obj["role"],
            content=_text(obj.get("content")),
            tool_calls=_dict_tool_calls(obj.get("tool_calls") or []),
            tool_call_id=obj.get("tool_call_id"),
            name=obj.get("name"),
        )
    role = _LC_ROLES.get(getattr(obj, "type", ""), "assistant")
    calls = [
        ToolCall(name=tc["name"], args=dict(tc.get("args") or {}), id=tc.get("id"))
        for tc in getattr(obj, "tool_calls", None) or []
    ]
    return Message(
        role=role,
        content=_text(getattr(obj, "content", None)),
        tool_calls=calls,
        tool_call_id=getattr(obj, "tool_call_id", None),
        name=getattr(obj, "name", None),
    )


def _text(content: Any) -> str | None:
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in content]
        return "".join(parts)
    return str(content)


def collect_tool_calls(messages: list[Message]) -> list[ToolCall]:
    """Tool calls in order, with results joined from tool messages by id."""
    results = {m.tool_call_id: m.content for m in messages if m.role == "tool" and m.tool_call_id}
    calls = []
    for msg in messages:
        for tc in msg.tool_calls:
            calls.append(tc.model_copy(update={"result": results.get(tc.id or "")}))
    return calls


def _usage(state: Mapping[str, Any], raw_messages: list[Any]) -> tuple[int, int]:
    usage = state.get("usage")
    entries = usage if isinstance(usage, list) else [usage] if usage else []
    tin = sum(int(u.get("tokens_in", 0)) for u in entries)
    tout = sum(int(u.get("tokens_out", 0)) for u in entries)
    for m in raw_messages:
        meta = getattr(m, "usage_metadata", None)
        if meta:
            tin += int(meta.get("input_tokens", 0))
            tout += int(meta.get("output_tokens", 0))
    return tin, tout


def _json_safe(value: Any) -> Any:
    try:
        return json.loads(json.dumps(value, default=str))
    except (TypeError, ValueError):
        return str(value)


def trajectory_from_state(
    case_id: str, state: Mapping[str, Any], latency_s: float, error: str | None = None
) -> Trajectory:
    raw_messages = list(state.get("messages") or [])
    messages = [to_message(m) for m in raw_messages]
    assistant = [m for m in messages if m.role == "assistant"]
    tokens_in, tokens_out = _usage(state, raw_messages)
    final_output = assistant[-1].content if assistant else None
    extra = {k: _json_safe(v) for k, v in state.items() if k not in {"messages", "usage"}}
    return Trajectory(
        case_id=case_id,
        messages=messages,
        tool_calls=collect_tool_calls(messages),
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        latency_s=latency_s,
        steps=len(assistant),
        final_state={**extra, "output": final_output},
        final_output=final_output,
        error=error,
        model=state.get("model"),
    )


def default_input(case: Case) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": case.input}]}


class LangGraphAdapter:
    """Run a compiled LangGraph graph. `graph` needs `.stream(input, config, stream_mode=...)`."""

    def __init__(
        self,
        graph: Any,
        *,
        input_builder: Callable[[Case], dict[str, Any]] = default_input,
        recursion_limit: int = 25,
    ) -> None:
        self.graph = graph
        self.input_builder = input_builder
        self.recursion_limit = recursion_limit

    def run(self, case: Case, *, repeat: int = 0) -> Trajectory:
        config = {
            "recursion_limit": self.recursion_limit,
            "configurable": {
                CONFIG_INTERCEPTOR: interceptor_for(case),
                CONFIG_REPEAT: repeat,
                CONFIG_CASE_ID: case.id,
            },
        }
        state: Mapping[str, Any] = self.input_builder(case)
        error = None
        start = time.perf_counter()
        try:
            for value in self.graph.stream(state, config, stream_mode="values"):
                state = value
        except Exception as exc:  # agent failures are data, not crashes
            error = f"{type(exc).__name__}: {exc}"
        return trajectory_from_state(case.id, state, time.perf_counter() - start, error)
