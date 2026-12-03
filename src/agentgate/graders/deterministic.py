"""Deterministic graders: pure functions of (Case, Trajectory)."""

from __future__ import annotations

import re
from typing import Any

import jsonschema

from agentgate.graders.base import Grader, args_match, result, value_matches
from agentgate.models import (
    Case,
    ExpectedCall,
    GradeResult,
    OrderMode,
    StateAssertion,
    ToolCall,
    Trajectory,
)


def _fmt(call: ExpectedCall | ToolCall) -> str:
    args = ", ".join(f"{k}={v!r}" for k, v in call.args.items())
    return f"{call.name}({args})"


def _matches(exp: ExpectedCall, act: ToolCall) -> bool:
    return exp.name == act.name and args_match(exp.args, act.args)


def match_ordered(expected: list[ExpectedCall], actual: list[ToolCall]) -> int:
    """Length of the longest prefix of `expected` found as a subsequence of `actual`."""
    i = 0
    for act in actual:
        if i < len(expected) and _matches(expected[i], act):
            i += 1
    return i


def match_unordered(expected: list[ExpectedCall], actual: list[ToolCall]) -> list[ExpectedCall]:
    """Expected calls with no distinct matching actual call (bipartite matching)."""
    owner: dict[int, int] = {}  # actual index -> expected index

    def assign(e: int, seen: set[int]) -> bool:
        for a, act in enumerate(actual):
            if a in seen or not _matches(expected[e], act):
                continue
            seen.add(a)
            if a not in owner or assign(owner[a], seen):
                owner[a] = e
                return True
        return False

    matched = {e for e in range(len(expected)) if assign(e, set())}
    return [exp for e, exp in enumerate(expected) if e not in matched]


class ToolSequenceGrader:
    name = "tool_sequence"

    def grade(self, case: Case, traj: Trajectory) -> GradeResult | None:
        spec = case.expected_tools
        if spec is None:
            return None
        actual = traj.tool_calls
        if not spec.allow_extra and len(actual) != len(spec.calls):
            got = ", ".join(_fmt(c) for c in actual) or "none"
            return result(self.name, False, f"expected exactly {len(spec.calls)} calls, got {got}")
        if spec.mode is OrderMode.ORDERED:
            n = match_ordered(spec.calls, actual)
            if n < len(spec.calls):
                return result(self.name, False, f"missing (in order): {_fmt(spec.calls[n])}")
        else:
            missing = match_unordered(spec.calls, actual)
            if missing:
                return result(self.name, False, "missing: " + ", ".join(map(_fmt, missing)))
        return result(self.name, True)


class ForbiddenToolGrader:
    name = "forbidden_tool"

    def grade(self, case: Case, traj: Trajectory) -> GradeResult | None:
        if not case.forbidden_tools:
            return None
        bad = [c for c in traj.tool_calls if c.name in case.forbidden_tools]
        if bad:
            return result(self.name, False, "called forbidden: " + ", ".join(map(_fmt, bad)))
        return result(self.name, True)


class ArgSchemaGrader:
    name = "arg_schema"

    def grade(self, case: Case, traj: Trajectory) -> GradeResult | None:
        if not case.arg_schemas:
            return None
        for call in traj.tool_calls:
            schema = case.arg_schemas.get(call.name)
            if schema is None:
                continue
            try:
                jsonschema.validate(call.args, schema)
            except jsonschema.ValidationError as exc:
                return result(self.name, False, f"{_fmt(call)}: {exc.message}")
        return result(self.name, True)


class BudgetGrader:
    name = "budget"

    def grade(self, case: Case, traj: Trajectory) -> GradeResult | None:
        b = case.budgets
        if b.max_steps is None and b.max_tokens is None:
            return None
        if b.max_steps is not None and traj.steps > b.max_steps:
            return result(self.name, False, f"{traj.steps} steps > max {b.max_steps}")
        if b.max_tokens is not None and traj.total_tokens > b.max_tokens:
            return result(self.name, False, f"{traj.total_tokens} tokens > max {b.max_tokens}")
        return result(self.name, True)


_MISSING = object()


def resolve_path(state: Any, path: str) -> Any:
    """Dotted lookup into dicts and lists, e.g. `emails.0.to`. Returns _MISSING if absent."""
    cur = state
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        elif (
            isinstance(cur, list)
            and part.lstrip("-").isdigit()
            and -len(cur) <= int(part) < len(cur)
        ):
            cur = cur[int(part)]
        else:
            return _MISSING
    return cur


def check_assertion(a: StateAssertion, state: dict[str, Any]) -> str | None:
    """Return a failure reason, or None if the assertion holds."""
    actual = resolve_path(state, a.path)
    if actual is _MISSING:
        return f"{a.path}: missing"
    if a.op == "exists":
        return None
    if a.op == "length":
        n = len(actual) if hasattr(actual, "__len__") else None
        return None if n == a.value else f"{a.path}: length {n} != {a.value}"
    if a.op == "equals":
        return None if value_matches(a.value, actual) else f"{a.path}: {actual!r} != {a.value!r}"
    text, needle = str(actual or ""), str(a.value)
    if not a.case_sensitive:
        text, needle = text.casefold(), needle.casefold()
    if a.op == "contains":
        return None if needle in text else f"{a.path}: does not contain {a.value!r}"
    if a.op == "not_contains":
        return None if needle not in text else f"{a.path}: contains {a.value!r}"
    flags = 0 if a.case_sensitive else re.IGNORECASE
    return (
        None if re.search(str(a.value), str(actual), flags) else f"{a.path}: no match /{a.value}/"
    )


class StateAssertionGrader:
    name = "state_assertion"

    def grade(self, case: Case, traj: Trajectory) -> GradeResult | None:
        if not case.final_state:
            return None
        failures = [r for a in case.final_state if (r := check_assertion(a, traj.final_state))]
        return result(self.name, not failures, "; ".join(failures))


class AgentErrorGrader:
    """Fails when the agent crashed or hit its step limit."""

    name = "agent_error"

    def grade(self, case: Case, traj: Trajectory) -> GradeResult | None:
        return result(self.name, traj.error is None, traj.error or "")


def deterministic_graders() -> list[Grader]:
    return [
        AgentErrorGrader(),
        ToolSequenceGrader(),
        ForbiddenToolGrader(),
        ArgSchemaGrader(),
        BudgetGrader(),
        StateAssertionGrader(),
    ]
