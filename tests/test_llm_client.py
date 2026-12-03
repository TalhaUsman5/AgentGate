from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agentgate.llm import LLMClient, resolve_model
from agentgate.llm.cache import DiskCache, cache_key


def _raw(content: str = "hi", calls: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content, "tool_calls": calls}}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 4},
    }


class RateLimitError(Exception):
    status_code = 429


def test_resolve_model_routes_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    name, kw = resolve_model("ollama/qwen2.5:1.5b")
    assert name == "openai/qwen2.5:1.5b"
    assert kw["api_base"] == "http://localhost:11434/v1"
    assert resolve_model("groq/llama-3.1-8b-instant") == ("groq/llama-3.1-8b-instant", {})


def test_parses_tool_calls_and_usage() -> None:
    calls = [{"id": "x", "function": {"name": "f", "arguments": {"a": 1}}}]
    client = LLMClient("ollama/m", completion_fn=lambda **kw: _raw("", calls))
    resp = client.complete([{"role": "user", "content": "q"}])
    assert resp.tool_calls[0].name == "f" and resp.tool_calls[0].arguments == '{"a": 1}'
    assert (resp.tokens_in, resp.tokens_out) == (11, 4)


def test_retries_429_with_exponential_backoff() -> None:
    attempts: list[int] = []
    sleeps: list[float] = []

    def flaky(**kw: Any) -> dict[str, Any]:
        attempts.append(1)
        if len(attempts) < 4:
            raise RateLimitError("slow down")
        return _raw()

    client = LLMClient("m", completion_fn=flaky, base_delay=0.5, sleep=sleeps.append)
    assert client.complete([]).content == "hi"
    assert sleeps == [0.5, 1.0, 2.0]


def test_gives_up_after_max_retries_and_does_not_retry_other_errors() -> None:
    def always_429(**kw: Any) -> Any:
        raise RateLimitError("no")

    with pytest.raises(RateLimitError):
        LLMClient("m", completion_fn=always_429, max_retries=2, sleep=lambda s: None).complete([])

    calls: list[int] = []

    def broken(**kw: Any) -> Any:
        calls.append(1)
        raise ValueError("bad request")

    with pytest.raises(ValueError):
        LLMClient("m", completion_fn=broken, sleep=lambda s: None).complete([])
    assert len(calls) == 1


def test_cache_key_depends_on_everything() -> None:
    base = cache_key("m", [{"role": "user", "content": "a"}], None, {"temperature": 0})
    assert base == cache_key("m", [{"role": "user", "content": "a"}], [], {"temperature": 0})
    assert base != cache_key("m2", [{"role": "user", "content": "a"}], None, {"temperature": 0})
    assert base != cache_key("m", [{"role": "user", "content": "b"}], None, {"temperature": 0})
    assert base != cache_key("m", [{"role": "user", "content": "a"}], None, {"temperature": 1})


def test_disk_cache_makes_reruns_free(tmp_path: Path) -> None:
    calls: list[int] = []

    def fn(**kw: Any) -> dict[str, Any]:
        calls.append(1)
        return _raw("answer")

    cache = DiskCache(tmp_path)
    msgs = [{"role": "user", "content": "q"}]
    first = LLMClient("m", cache=cache, completion_fn=fn).complete(msgs, seed=0)
    second = LLMClient("m", cache=DiskCache(tmp_path), completion_fn=fn).complete(msgs, seed=0)
    third = LLMClient("m", cache=cache, completion_fn=fn).complete(msgs, seed=1)
    assert len(calls) == 2
    assert not first.cached and second.cached and not third.cached
    assert second.content == "answer" and second.tokens_in == 11


def test_disk_cache_ignores_corrupt_entries(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    cache.set("abcd", {"x": 1})
    (tmp_path / "ab" / "abcd.json").write_text("{not json")
    assert cache.get("abcd") is None
