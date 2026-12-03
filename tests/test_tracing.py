from __future__ import annotations

import time
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agentgate.graders.deterministic import deterministic_graders
from agentgate.models import Case
from agentgate.runner import new_meta, run_suite
from agentgate.tracing import PhoenixTracer, TracingError, preflight
from examples.toy_agent.agent import build_adapter
from tests.conftest import FakeLLM, reply, tool_call

# One global tracer provider per process (OpenTelemetry allows setting it only once).
_EXPORTER = InMemorySpanExporter()
_TRACER: PhoenixTracer | None = None


@pytest.fixture
def tracer() -> Iterator[tuple[PhoenixTracer, InMemorySpanExporter]]:
    global _TRACER
    if _TRACER is None:
        _TRACER = PhoenixTracer.setup("http://phoenix.test:6006", exporter=_EXPORTER)
    _EXPORTER.clear()
    yield _TRACER, _EXPORTER


def _llm() -> FakeLLM:
    return FakeLLM([reply(None, tool_call("get_weather", city="paris")), reply("18 C")])


def test_case_span_nests_graph_and_llm_spans(
    tracer: tuple[PhoenixTracer, InMemorySpanExporter],
) -> None:
    from agentgate.llm import LLMClient

    t, exporter = tracer
    responses = iter(
        [
            {
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "1",
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": '{"city": "paris"}',
                                    },
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 7},
            },
            {"choices": [{"message": {"content": "18 C"}}], "usage": {"prompt_tokens": 60}},
        ]
    )
    client = LLMClient("ollama/m", completion_fn=lambda **kw: next(responses))
    results = run_suite(
        [Case(id="w", input="weather in paris?")],
        build_adapter(client),
        deterministic_graders(),
        meta=new_meta("s", "m", 1, None, None),
        pricer=lambda i, o: 0.0,
        tracer=t,
    )
    run = results.runs[0]
    assert run.trace_id and len(run.trace_id) == 32
    assert run.trace_url == f"http://phoenix.test:6006/redirects/traces/{run.trace_id}"
    spans = exporter.get_finished_spans()
    ours = [s for s in spans if format(s.context.trace_id, "032x") == run.trace_id]
    names = [s.name for s in ours]
    assert "agentgate.case w" in names and "LangGraph" in names
    llm = [s for s in ours if s.name == "llm.complete"]
    assert len(llm) == 2
    attrs: Any = llm[0].attributes
    assert attrs["openinference.span.kind"] == "LLM"
    assert attrs["llm.token_count.prompt"] == 50
    assert attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"] == (
        "get_weather"
    )
    root = next(s for s in ours if s.name == "agentgate.case w")
    assert root.parent is None and root.attributes is not None
    assert root.attributes["agentgate.case_id"] == "w"


def test_separate_cases_get_separate_traces(
    tracer: tuple[PhoenixTracer, InMemorySpanExporter],
) -> None:
    t, _ = tracer
    results = run_suite(
        [Case(id="a", input="x"), Case(id="b", input="y")],
        build_adapter(FakeLLM(lambda m: reply("ok"))),
        [],
        meta=new_meta("s", "m", 2, None, None),
        pricer=lambda i, o: 0.0,
        tracer=t,
    )
    ids = [r.trace_id for r in results.runs]
    assert len(set(ids)) == 4 and all(ids)


def test_preflight_reports_auth_and_connection_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_post(status: int) -> Any:
        return lambda *a, **kw: httpx.Response(status)

    monkeypatch.setattr(httpx, "post", fake_post(200))
    preflight("http://p")
    monkeypatch.setattr(httpx, "post", fake_post(401))
    with pytest.raises(TracingError, match="PHOENIX_API_KEY"):
        preflight("http://p")

    def refuse(*a: Any, **kw: Any) -> Any:
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", refuse)
    with pytest.raises(TracingError, match="cannot reach"):
        preflight("http://p")


@pytest.mark.phoenix
def test_spans_arrive_in_real_phoenix() -> None:
    """Needs `docker compose up -d phoenix`. Exports through OTLP/HTTP and reads back."""
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    from agentgate.tracing import phoenix_url

    base = phoenix_url()
    preflight(base)
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=f"{base}/v1/traces")))
    t = PhoenixTracer(provider, base, project="default")
    with t.case_span(Case(id="phoenix_probe", input="ping"), 0) as trace_id:
        pass
    provider.force_flush()
    assert trace_id is not None
    for _ in range(20):
        resp = httpx.get(f"{base}/v1/projects/default/spans", params={"limit": 200})
        resp.raise_for_status()
        if any(s["context"]["trace_id"] == trace_id for s in resp.json()["data"]):
            return
        time.sleep(0.5)
    pytest.fail("span did not arrive in Phoenix")
