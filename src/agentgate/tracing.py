"""OpenTelemetry / OpenInference tracing to a self-hosted Arize Phoenix.

Each case run gets a root span `agentgate.case`; LangGraph nodes (via the OpenInference
LangChain instrumentor) and every LLM call (spans from LLMClient, cache hits included)
nest under it, so the trace id in results.json links to the whole run in Phoenix.

Needs the `tracing` extra. Start Phoenix with `docker compose up -d phoenix`.
"""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from typing import Any

from opentelemetry import trace

from agentgate.models import Case

DEFAULT_PHOENIX_URL = "http://localhost:6006"
DEFAULT_PROJECT = "agentgate"


def phoenix_url(url: str | None = None) -> str:
    return (url or os.environ.get("PHOENIX_URL") or DEFAULT_PHOENIX_URL).rstrip("/")


class TracingError(RuntimeError):
    """Phoenix is unreachable or rejects traces (e.g. auth enabled without PHOENIX_API_KEY)."""


def auth_headers() -> dict[str, str]:
    key = os.environ.get("PHOENIX_API_KEY")
    return {"Authorization": f"Bearer {key}"} if key else {}


def preflight(base_url: str, timeout_s: float = 5.0) -> None:
    """POST an empty OTLP request so a bad URL or a 401 fails loudly instead of every span
    export failing silently in the background."""
    import httpx

    headers = {"Content-Type": "application/x-protobuf", **auth_headers()}
    try:
        resp = httpx.post(f"{base_url}/v1/traces", content=b"", headers=headers, timeout=timeout_s)
    except httpx.HTTPError as exc:
        raise TracingError(f"cannot reach Phoenix at {base_url}: {exc}") from exc
    if resp.status_code in (401, 403):
        raise TracingError(
            f"Phoenix at {base_url} rejected traces ({resp.status_code}). Set PHOENIX_API_KEY, "
            "or disable auth for a local instance (see docker-compose.yml)."
        )
    if resp.status_code >= 400:
        raise TracingError(f"Phoenix at {base_url} returned {resp.status_code} for /v1/traces")


def trace_id_hex(span: trace.Span) -> str | None:
    ctx = span.get_span_context()
    return format(ctx.trace_id, "032x") if ctx.is_valid else None


class PhoenixTracer:
    def __init__(self, provider: Any, base_url: str, project: str = DEFAULT_PROJECT) -> None:
        self.provider = provider
        self.base_url = base_url
        self.project = project
        self._tracer = provider.get_tracer("agentgate")

    @classmethod
    def setup(
        cls,
        url: str | None = None,
        *,
        project: str = DEFAULT_PROJECT,
        exporter: Any = None,
        instrument_langchain: bool = True,
    ) -> PhoenixTracer:
        """Create a tracer provider exporting to Phoenix (or `exporter`), make it global,
        and instrument LangChain/LangGraph."""
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        base = phoenix_url(url)
        if exporter is None:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            preflight(base)
            exporter = OTLPSpanExporter(endpoint=f"{base}/v1/traces", headers=auth_headers())
        resource = Resource.create({"openinference.project.name": project})
        provider = TracerProvider(resource=resource)
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        trace.set_tracer_provider(provider)
        if instrument_langchain:
            from openinference.instrumentation.langchain import LangChainInstrumentor

            instrumentor = LangChainInstrumentor()
            if not instrumentor.is_instrumented_by_opentelemetry:
                instrumentor.instrument(tracer_provider=provider)
        return cls(provider, base, project)

    @contextlib.contextmanager
    def case_span(self, case: Case, repeat: int) -> Iterator[str | None]:
        attrs = {
            "openinference.span.kind": "CHAIN",
            "input.value": case.input,
            "agentgate.case_id": case.id,
            "agentgate.repeat": repeat,
            "agentgate.tags": list(case.tags),
        }
        with self._tracer.start_as_current_span(f"agentgate.case {case.id}", attributes=attrs) as s:
            yield trace_id_hex(s)

    def trace_url(self, trace_id: str) -> str | None:
        return f"{self.base_url}/redirects/traces/{trace_id}"

    def shutdown(self) -> None:
        self.provider.force_flush()
        self.provider.shutdown()
