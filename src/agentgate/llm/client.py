"""Thin LiteLLM wrapper: model routing, retry with exponential backoff on 429, disk cache."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any, Protocol

from pydantic import BaseModel, Field

DEFAULT_MODEL = "ollama/qwen2.5:1.5b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"


class LLMToolCall(BaseModel):
    id: str
    name: str
    arguments: str
    """Raw JSON string, exactly as the model produced it."""


class LLMResponse(BaseModel):
    content: str | None = None
    tool_calls: list[LLMToolCall] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    model: str = ""
    latency_s: float = 0.0
    cached: bool = False


class Cache(Protocol):
    def get(self, key: str) -> dict[str, Any] | None: ...
    def set(self, key: str, value: dict[str, Any]) -> None: ...


class ChatModel(Protocol):
    """Anything that can complete a chat. LLMClient is the real one; tests use fakes."""

    model: str

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        **params: Any,
    ) -> LLMResponse: ...


def default_model() -> str:
    return os.environ.get("AGENTGATE_MODEL") or DEFAULT_MODEL


def resolve_model(model: str) -> tuple[str, dict[str, Any]]:
    """Map an AgentGate model name to a LiteLLM model name plus connection kwargs.

    `ollama/<name>` goes through Ollama's OpenAI-compatible endpoint. Anything else
    (e.g. `groq/...`, `gemini/...`) is passed to LiteLLM, which reads keys from the env.
    """
    if model.startswith("ollama/"):
        base = os.environ.get("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        return "openai/" + model.removeprefix("ollama/"), {"api_base": base, "api_key": "ollama"}
    return model, {}


def is_rate_limit(exc: BaseException) -> bool:
    status = getattr(exc, "status_code", None)
    return status == 429 or "RateLimit" in type(exc).__name__


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def parse_response(raw: Any, model: str, latency_s: float) -> LLMResponse:
    """Convert a LiteLLM/OpenAI-shaped response (object or dict) into an LLMResponse."""
    message = _get(_get(raw, "choices")[0], "message")
    calls = []
    for i, tc in enumerate(_get(message, "tool_calls") or []):
        fn = _get(tc, "function")
        args = _get(fn, "arguments") or "{}"
        calls.append(
            LLMToolCall(
                id=_get(tc, "id") or f"call_{i}",
                name=_get(fn, "name"),
                arguments=args if isinstance(args, str) else _dumps(args),
            )
        )
    usage = _get(raw, "usage") or {}
    return LLMResponse(
        content=_get(message, "content"),
        tool_calls=calls,
        tokens_in=int(_get(usage, "prompt_tokens", 0) or 0),
        tokens_out=int(_get(usage, "completion_tokens", 0) or 0),
        model=model,
        latency_s=latency_s,
    )


def _dumps(obj: Any) -> str:
    import json

    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def _litellm_completion(**kwargs: Any) -> Any:
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    import litellm

    litellm.suppress_debug_info = True
    return litellm.completion(**kwargs)


class LLMClient:
    """Chat completion with a disk cache in front and retry/backoff on rate limits."""

    def __init__(
        self,
        model: str | None = None,
        *,
        cache: Cache | None = None,
        completion_fn: Callable[..., Any] | None = None,
        max_retries: int = 5,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model or default_model()
        self.cache = cache
        self._completion = completion_fn or _litellm_completion
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self._sleep = sleep

    def complete(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        **params: Any,
    ) -> LLMResponse:
        key = None
        if self.cache is not None:
            from agentgate.llm.cache import cache_key

            key = cache_key(self.model, messages, tools, params)
            hit = self.cache.get(key)
            if hit is not None:
                return LLMResponse.model_validate({**hit, "cached": True})
        response = self._call_with_retry(messages, tools, params)
        if self.cache is not None and key is not None:
            self.cache.set(key, response.model_dump(exclude={"cached"}))
        return response

    def _call_with_retry(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        params: dict[str, Any],
    ) -> LLMResponse:
        litellm_model, conn = resolve_model(self.model)
        kwargs: dict[str, Any] = {"model": litellm_model, "messages": messages, **conn, **params}
        if tools:
            kwargs["tools"] = tools
        for attempt in range(self.max_retries + 1):
            start = time.perf_counter()
            try:
                raw = self._completion(**kwargs)
            except Exception as exc:
                if not is_rate_limit(exc) or attempt == self.max_retries:
                    raise
                self._sleep(min(self.base_delay * 2**attempt, self.max_delay))
                continue
            return parse_response(raw, self.model, time.perf_counter() - start)
        raise AssertionError("unreachable")  # pragma: no cover
