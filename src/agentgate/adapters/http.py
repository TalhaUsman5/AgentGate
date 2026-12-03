"""Adapter for agents behind an HTTP endpoint.

Request (POST JSON): {"case_id", "input", "repeat", "injection": {...} | null}
The server is responsible for planting `injection.payload` into the output of
`injection.target_tool` when present.

Response JSON: any subset of Trajectory fields (messages, tool_calls, tokens_in,
tokens_out, steps, final_state, final_output, model, latency_s). If `tool_calls` is
missing it is derived from `messages`; if `latency_s` is missing it is measured.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from agentgate.adapters.langgraph import collect_tool_calls, to_message
from agentgate.models import Case, Trajectory


class HTTPAdapter:
    def __init__(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout_s: float = 300.0,
        client: httpx.Client | None = None,
    ) -> None:
        self.url = url
        self.client = client or httpx.Client(timeout=timeout_s, headers=headers)

    def _request_body(self, case: Case, repeat: int) -> dict[str, Any]:
        return {
            "case_id": case.id,
            "input": case.input,
            "repeat": repeat,
            "injection": case.injection.model_dump() if case.injection else None,
        }

    def run(self, case: Case, *, repeat: int = 0) -> Trajectory:
        start = time.perf_counter()
        try:
            resp = self.client.post(self.url, json=self._request_body(case, repeat))
            resp.raise_for_status()
            data: dict[str, Any] = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            return Trajectory(
                case_id=case.id,
                latency_s=time.perf_counter() - start,
                error=f"{type(exc).__name__}: {exc}",
            )
        data.setdefault("latency_s", time.perf_counter() - start)
        data["messages"] = [to_message(m).model_dump() for m in data.get("messages") or []]
        traj = Trajectory.model_validate({**data, "case_id": case.id})
        if not traj.tool_calls and traj.messages:
            traj.tool_calls = collect_tool_calls(traj.messages)
        if not traj.steps:
            traj.steps = sum(1 for m in traj.messages if m.role == "assistant")
        if traj.final_output is None and traj.messages:
            traj.final_output = next(
                (m.content for m in reversed(traj.messages) if m.role == "assistant"), None
            )
        traj.final_state.setdefault("output", traj.final_output)
        return traj
