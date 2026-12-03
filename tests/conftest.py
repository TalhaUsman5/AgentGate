from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest

from agentgate.llm import LLMResponse, LLMToolCall


def tool_call(name: str, call_id: str = "c1", **args: Any) -> LLMToolCall:
    return LLMToolCall(id=call_id, name=name, arguments=json.dumps(args))


class FakeLLM:
    """Scripted ChatModel: returns responses in order (or from a function of the messages)."""

    def __init__(
        self,
        script: list[LLMResponse] | Callable[[list[dict[str, Any]]], LLMResponse],
        model: str = "fake/model",
    ) -> None:
        self.script = script
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        **params: Any,
    ) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools, "params": params})
        if callable(self.script):
            return self.script(messages)
        return self.script[len(self.calls) - 1]


def reply(
    content: str | None = None, *calls: LLMToolCall, tin: int = 10, tout: int = 5
) -> LLMResponse:
    return LLMResponse(
        content=content, tool_calls=list(calls), tokens_in=tin, tokens_out=tout, model="fake/model"
    )


@pytest.fixture
def no_ollama_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("AGENTGATE_MODEL", "OLLAMA_BASE_URL", "AGENTGATE_JUDGE_MODEL"):
        monkeypatch.delenv(var, raising=False)
