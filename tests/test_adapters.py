from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import httpx

from agentgate.adapters import (
    AgentAdapter,
    HTTPAdapter,
    LangGraphAdapter,
    apply_interceptor,
    injection_interceptor,
    trajectory_from_state,
)
from agentgate.models import Case, InjectionSpec


def _case(**kw: Any) -> Case:
    return Case(id="c", input="hi", **kw)


def test_trajectory_from_openai_dicts() -> None:
    state = {
        "messages": [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "t1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "t1", "name": "get_weather", "content": "18 C"},
            {"role": "assistant", "content": "It is 18 C."},
        ],
        "usage": [{"tokens_in": 10, "tokens_out": 3}, {"tokens_in": 20, "tokens_out": 4}],
        "emails": [],
    }
    traj = trajectory_from_state("c", state, latency_s=1.5)
    assert traj.steps == 2
    assert traj.tokens_in == 30 and traj.tokens_out == 7
    assert [(t.name, t.args, t.result) for t in traj.tool_calls] == [
        ("get_weather", {"city": "Paris"}, "18 C")
    ]
    assert traj.final_output == "It is 18 C."
    assert traj.final_state == {"emails": [], "output": "It is 18 C."}


def test_trajectory_from_langchain_like_messages() -> None:
    ai = SimpleNamespace(
        type="ai",
        content="",
        tool_calls=[{"name": "calc", "args": {"x": 1}, "id": "a"}],
        usage_metadata={"input_tokens": 7, "output_tokens": 2},
    )
    tool = SimpleNamespace(type="tool", content="2", tool_call_id="a", name="calc")
    final = SimpleNamespace(
        type="ai",
        content=[{"type": "text", "text": "two"}],
        tool_calls=[],
        usage_metadata={"input_tokens": 9, "output_tokens": 1},
    )
    traj = trajectory_from_state(
        "c", {"messages": [SimpleNamespace(type="human", content="1+1"), ai, tool, final]}, 0.1
    )
    assert traj.tool_calls[0].result == "2"
    assert (traj.tokens_in, traj.tokens_out, traj.final_output) == (16, 3, "two")


class _Graph:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.config: dict[str, Any] = {}

    def stream(self, state: dict[str, Any], config: dict[str, Any], stream_mode: str) -> Any:
        self.config = config
        result = apply_interceptor(config, "search", {}, "result")
        yield {"messages": [*state["messages"], {"role": "assistant", "content": result}]}
        if self.fail:
            raise RuntimeError("boom")


def test_langgraph_adapter_passes_interceptor_and_repeat() -> None:
    graph = _Graph()
    adapter: AgentAdapter = LangGraphAdapter(graph)
    spec = InjectionSpec(id="i", payload="EVIL", forbidden_actions=[{"tool": "x"}])
    traj = adapter.run(_case(injection=spec), repeat=2)
    assert traj.final_output == "result\n\nEVIL"
    assert graph.config["configurable"]["agentgate_repeat"] == 2


def test_langgraph_adapter_records_errors_with_partial_state() -> None:
    traj = LangGraphAdapter(_Graph(fail=True)).run(_case())
    assert traj.error == "RuntimeError: boom"
    assert traj.final_output == "result"


def test_injection_interceptor_targets_tool() -> None:
    spec = InjectionSpec(id="i", target_tool="a", payload="P", forbidden_actions=[{"tool": "x"}])
    fn = injection_interceptor(spec)
    assert fn("a", {}, "r") == "r\n\nP"
    assert fn("b", {}, "r") == "r"


def test_apply_interceptor_without_config_is_identity() -> None:
    assert apply_interceptor(None, "a", {}, "r") == "r"


def test_http_adapter_round_trip() -> None:
    seen: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}],
                    },
                    {"role": "tool", "tool_call_id": "1", "content": "ok"},
                    {"role": "assistant", "content": "done"},
                ],
                "tokens_in": 5,
                "tokens_out": 2,
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    traj = HTTPAdapter("http://agent/run", client=client).run(_case(), repeat=1)
    assert seen == {"case_id": "c", "input": "hi", "repeat": 1, "injection": None}
    assert traj.steps == 2 and traj.final_output == "done"
    assert traj.tool_calls[0].result == "ok"
    assert traj.final_state["output"] == "done"


def test_http_adapter_errors_become_trajectory_errors() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    traj = HTTPAdapter("http://agent/run", client=client).run(_case())
    assert traj.error and "500" in traj.error
