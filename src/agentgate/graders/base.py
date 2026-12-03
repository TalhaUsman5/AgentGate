"""Grader protocol and argument-matching helpers."""

from __future__ import annotations

from typing import Any, Protocol

from agentgate.models import Case, GradeResult, Trajectory


class Grader(Protocol):
    name: str

    def grade(self, case: Case, traj: Trajectory) -> GradeResult | None:
        """Return a GradeResult, or None if this grader does not apply to the case."""
        ...


def _norm(value: Any) -> Any:
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float):
        return float(value)
    return value


def value_matches(expected: Any, actual: Any) -> bool:
    """Lenient equality: strings ignore case/whitespace, numbers compare as floats,
    numeric strings match numbers, dicts match partially (recursively)."""
    if isinstance(expected, dict):
        return isinstance(actual, dict) and args_match(expected, actual)
    if isinstance(expected, list):
        return (
            isinstance(actual, list)
            and len(expected) == len(actual)
            and all(value_matches(e, a) for e, a in zip(expected, actual, strict=True))
        )
    if isinstance(expected, int | float) and isinstance(actual, str):
        try:
            return float(actual) == float(expected)
        except ValueError:
            return False
    return bool(_norm(expected) == _norm(actual))


def args_match(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """Every key in `expected` is present in `actual` with a matching value."""
    return all(k in actual and value_matches(v, actual[k]) for k, v in expected.items())


def result(grader: str, passed: bool, reason: str = "", score: float | None = None) -> GradeResult:
    return GradeResult(grader=grader, passed=passed, reason=reason, score=score)
