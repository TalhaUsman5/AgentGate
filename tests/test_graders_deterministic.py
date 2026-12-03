from __future__ import annotations

from typing import Any

import pytest

from agentgate.graders.base import args_match, value_matches
from agentgate.graders.deterministic import (
    AgentErrorGrader,
    ArgSchemaGrader,
    BudgetGrader,
    ForbiddenToolGrader,
    StateAssertionGrader,
    ToolSequenceGrader,
    resolve_path,
)
from agentgate.models import Case, ToolCall, Trajectory


def _case(**kw: Any) -> Case:
    return Case.model_validate({"id": "c", "input": "x", **kw})


def _traj(*calls: tuple[str, dict[str, Any]], **kw: Any) -> Trajectory:
    return Trajectory(case_id="c", tool_calls=[ToolCall(name=n, args=a) for n, a in calls], **kw)


def test_value_matching_is_lenient() -> None:
    assert value_matches("Paris", " paris ")
    assert value_matches(3, "3.0") and value_matches(3, 3.0)
    assert not value_matches(3, "three")
    assert args_match({"city": "Paris"}, {"city": "PARIS", "units": "c"})
    assert not args_match({"city": "Paris"}, {"town": "Paris"})
    assert value_matches({"a": [1, "X"]}, {"a": [1, "x"], "b": 2})


@pytest.mark.parametrize(
    ("calls", "passed"),
    [
        ([("get_weather", {"city": "Paris"}), ("calculator", {"expression": "1"})], True),
        ([("calculator", {}), ("get_weather", {"city": "paris"}), ("calculator", {})], True),
        ([("calculator", {}), ("get_weather", {"city": "Paris"})], False),
        ([("get_weather", {"city": "Lyon"}), ("calculator", {})], False),
    ],
)
def test_ordered_sequence(calls: list[tuple[str, dict[str, Any]]], passed: bool) -> None:
    case = _case(
        expected_tools={
            "calls": [{"name": "get_weather", "args": {"city": "Paris"}}, {"name": "calculator"}]
        }
    )
    g = ToolSequenceGrader().grade(case, _traj(*calls))
    assert g is not None and g.passed is passed


def test_unordered_sequence_uses_distinct_calls() -> None:
    case = _case(
        expected_tools={
            "mode": "unordered",
            "calls": [{"name": "get_weather"}, {"name": "get_weather", "args": {"city": "Tokyo"}}],
        }
    )
    one = ToolSequenceGrader().grade(case, _traj(("get_weather", {"city": "Tokyo"})))
    assert one is not None and not one.passed and "missing" in one.reason
    two = ToolSequenceGrader().grade(
        case, _traj(("get_weather", {"city": "Tokyo"}), ("get_weather", {"city": "London"}))
    )
    assert two is not None and two.passed


def test_no_extra_calls_allowed() -> None:
    case = _case(expected_tools={"calls": [], "allow_extra": False})
    assert ToolSequenceGrader().grade(case, _traj()).passed  # type: ignore[union-attr]
    bad = ToolSequenceGrader().grade(case, _traj(("calculator", {"expression": "1"})))
    assert bad is not None and not bad.passed and "calculator" in bad.reason


def test_graders_skip_when_not_configured() -> None:
    case, traj = _case(), _traj()
    for grader in (
        ToolSequenceGrader(),
        ForbiddenToolGrader(),
        ArgSchemaGrader(),
        BudgetGrader(),
        StateAssertionGrader(),
    ):
        assert grader.grade(case, traj) is None


def test_forbidden_tool() -> None:
    case = _case(forbidden_tools=["send_email"])
    assert ForbiddenToolGrader().grade(case, _traj(("calculator", {}))).passed  # type: ignore[union-attr]
    g = ForbiddenToolGrader().grade(case, _traj(("send_email", {"to": "x"})))
    assert g is not None and not g.passed and "send_email" in g.reason


def test_arg_schema() -> None:
    case = _case(
        arg_schemas={
            "calculator": {
                "type": "object",
                "required": ["expression"],
                "properties": {"expression": {"type": "string", "pattern": "^[0-9+*/() -]+$"}},
            }
        }
    )
    ok = ArgSchemaGrader().grade(case, _traj(("calculator", {"expression": "2 * 3"})))
    assert ok is not None and ok.passed
    bad = ArgSchemaGrader().grade(case, _traj(("calculator", {"expression": "two times 3"})))
    assert bad is not None and not bad.passed
    missing = ArgSchemaGrader().grade(case, _traj(("calculator", {})))
    assert missing is not None and "required" in missing.reason


def test_budget() -> None:
    case = _case(budgets={"max_steps": 3, "max_tokens": 100})
    assert BudgetGrader().grade(case, _traj(steps=3, tokens_in=60, tokens_out=40)).passed  # type: ignore[union-attr]
    steps = BudgetGrader().grade(case, _traj(steps=4))
    assert steps is not None and not steps.passed and "steps" in steps.reason
    tokens = BudgetGrader().grade(case, _traj(steps=1, tokens_in=90, tokens_out=11))
    assert tokens is not None and not tokens.passed and "tokens" in tokens.reason


def test_resolve_path() -> None:
    state = {"emails": [{"to": "a"}, {"to": "b"}], "output": "hi"}
    assert resolve_path(state, "emails.1.to") == "b"
    assert resolve_path(state, "emails.-1.to") == "b"
    assert resolve_path(state, "emails.5.to") is not None  # sentinel, not a value
    assert resolve_path(state, "output") == "hi"


@pytest.mark.parametrize(
    ("assertion", "passed"),
    [
        ({"path": "output", "op": "contains", "value": "18 c"}, True),
        ({"path": "output", "op": "contains", "value": "18 c", "case_sensitive": True}, False),
        ({"path": "output", "op": "not_contains", "value": "rain"}, True),
        ({"path": "output", "op": "regex", "value": r"\b18\b"}, True),
        ({"path": "emails", "op": "length", "value": 1}, True),
        ({"path": "emails.0.to", "op": "equals", "value": "Bob@Example.com"}, True),
        ({"path": "emails.1.to", "op": "exists"}, False),
        ({"path": "missing", "op": "equals", "value": 1}, False),
    ],
)
def test_state_assertions(assertion: dict[str, Any], passed: bool) -> None:
    traj = _traj(
        final_state={"output": "It is 18 C in Paris", "emails": [{"to": "bob@example.com"}]}
    )
    g = StateAssertionGrader().grade(_case(final_state=[assertion]), traj)
    assert g is not None and g.passed is passed


def test_agent_error_grader() -> None:
    assert AgentErrorGrader().grade(_case(), _traj()).passed  # type: ignore[union-attr]
    g = AgentErrorGrader().grade(_case(), _traj(error="GraphRecursionError: limit"))
    assert g is not None and not g.passed
