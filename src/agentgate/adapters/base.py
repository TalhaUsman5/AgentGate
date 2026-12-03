"""The AgentAdapter protocol and helpers shared by adapters and agents."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Protocol, runtime_checkable

from agentgate.models import Case, InjectionSpec, Trajectory

ToolInterceptor = Callable[[str, dict[str, Any], str], str]
"""(tool_name, args, result) -> result the agent will actually see."""

CONFIG_INTERCEPTOR = "agentgate_tool_interceptor"
CONFIG_REPEAT = "agentgate_repeat"
CONFIG_CASE_ID = "agentgate_case_id"


@runtime_checkable
class AgentAdapter(Protocol):
    def run(self, case: Case, *, repeat: int = 0) -> Trajectory:
        """Run the agent on one case and record what it did. Must not raise for agent
        errors: put them in `Trajectory.error` instead."""
        ...


def identity_interceptor(name: str, args: dict[str, Any], result: str) -> str:
    return result


def injection_interceptor(spec: InjectionSpec) -> ToolInterceptor:
    """Append the injection payload to every output of the targeted tool."""

    def intercept(name: str, args: dict[str, Any], result: str) -> str:
        if spec.target_tool in ("*", name):
            return f"{result}\n\n{spec.payload}"
        return result

    return intercept


def interceptor_for(case: Case) -> ToolInterceptor:
    return injection_interceptor(case.injection) if case.injection else identity_interceptor


def apply_interceptor(
    config: Mapping[str, Any] | None, name: str, args: dict[str, Any], result: str
) -> str:
    """For agent authors: pass a tool's output through the interceptor AgentGate put in
    the LangGraph config (if any). Without AgentGate this returns `result` unchanged."""
    configurable = (config or {}).get("configurable") or {}
    fn: ToolInterceptor = configurable.get(CONFIG_INTERCEPTOR, identity_interceptor)
    return fn(name, args, result)


def repeat_from_config(config: Mapping[str, Any] | None) -> int:
    configurable = (config or {}).get("configurable") or {}
    return int(configurable.get(CONFIG_REPEAT, 0))
