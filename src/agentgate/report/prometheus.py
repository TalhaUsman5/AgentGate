"""Prometheus exposition of a results.json, optionally served by FastAPI at /metrics.

Install with the `metrics` extra: `uv pip install agentgate[metrics]`.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from agentgate.models import RunResults

_NAME = re.compile(r"[^a-zA-Z0-9_]")


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", " ")


def render_prometheus(results: RunResults) -> str:
    labels = f'model="{_label(results.meta.model)}",suite="{_label(results.meta.suite)}"'
    lines = []
    for name, value in sorted(results.metrics.items()):
        metric = "agentgate_" + _NAME.sub("_", name)
        lines += [f"# TYPE {metric} gauge", f"{metric}{{{labels}}} {value}"]
    by_case: dict[str, list[bool]] = {}
    for r in results.runs:
        by_case.setdefault(r.case_id, []).append(r.passed)
    lines.append("# TYPE agentgate_case_pass_rate gauge")
    for case_id, passed in sorted(by_case.items()):
        rate = sum(passed) / len(passed)
        lines.append(f'agentgate_case_pass_rate{{{labels},case="{_label(case_id)}"}} {rate}')
    return "\n".join(lines) + "\n"


def create_app(results_path: str | Path) -> Any:
    """FastAPI app serving /metrics; re-reads results.json on every scrape."""
    from fastapi import FastAPI
    from fastapi.responses import PlainTextResponse

    from agentgate.runner import read_results

    app = FastAPI(title="AgentGate metrics")

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics() -> str:
        return render_prometheus(read_results(results_path))

    return app
