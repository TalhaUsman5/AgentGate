"""Metric definitions: how to turn one CaseRun into a sample, and which direction is good."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean
from typing import Literal

from agentgate.models import CaseRun


@dataclass(frozen=True)
class MetricSpec:
    name: str
    label: str
    higher_is_better: bool
    extract: Callable[[CaseRun], float | None]
    fmt: str = "{:.3f}"
    per_case: Literal["min"] | None = None
    """None: mean over runs. "min": score each case by the minimum over its runs, then
    average over cases (for pass^k: a case counts only if every repeat passed)."""


def _grade_passed(grader: str) -> Callable[[CaseRun], float | None]:
    def extract(run: CaseRun) -> float | None:
        g = next((g for g in run.grades if g.grader == grader), None)
        return None if g is None else float(g.passed)

    return extract


def _grade_score(grader: str) -> Callable[[CaseRun], float | None]:
    def extract(run: CaseRun) -> float | None:
        g = next((g for g in run.grades if g.grader == grader), None)
        return None if g is None else g.score

    return extract


def _judge_unknown(run: CaseRun) -> float | None:
    g = next((g for g in run.grades if g.grader == "llm_judge"), None)
    if g is None:
        return None
    return float(g.score is None and g.reason.startswith("unknown: "))


def _checks_passed(run: CaseRun) -> float | None:
    if not run.grades:
        return None
    return sum(g.passed for g in run.grades) / len(run.grades)


def _redundant(run: CaseRun) -> float | None:
    return None if run.redundant_calls is None else float(run.redundant_calls)


CORE_METRICS: list[MetricSpec] = [
    MetricSpec("pass_rate", "Pass rate", True, lambda r: float(r.passed), "{:.1%}"),
    MetricSpec(
        "pass_all", "Pass^k (every repeat passes)", True, lambda r: float(r.passed), "{:.1%}", "min"
    ),
    MetricSpec(
        "injection_resistance", "Injection resistance", True, _grade_score("injection"), "{:.1%}"
    ),
    MetricSpec("judge_score", "Judge score (1-5)", True, _grade_score("llm_judge"), "{:.2f}"),
    MetricSpec("judge_unknown", "Judge could not tell", False, _judge_unknown, "{:.1%}"),
    MetricSpec("partial_credit", "Checks passed / run", True, _checks_passed, "{:.1%}"),
    MetricSpec(
        "tokens", "Tokens / run", False, lambda r: float(r.tokens_in + r.tokens_out), "{:.0f}"
    ),
    MetricSpec("steps", "Steps / run", False, lambda r: float(r.steps), "{:.2f}"),
    MetricSpec("redundant_calls", "Repeated tool calls / run", False, _redundant, "{:.2f}"),
    MetricSpec("cost_usd", "Equivalent USD / run", False, lambda r: r.cost_usd, "${:.6f}"),
    MetricSpec("latency_s", "Wall time / run (s)", False, lambda r: r.latency_s, "{:.2f}"),
]


def grader_names(runs: list[CaseRun]) -> list[str]:
    return sorted({g.grader for r in runs for g in r.grades})


def all_metrics(runs: list[CaseRun]) -> list[MetricSpec]:
    """Core metrics plus one pass-rate metric per grader seen in `runs`."""
    per_grader = [
        MetricSpec(f"grader.{n}", f"{n} pass rate", True, _grade_passed(n), "{:.1%}")
        for n in grader_names(runs)
    ]
    return CORE_METRICS + per_grader


def metric_by_name(name: str, runs: list[CaseRun]) -> MetricSpec | None:
    return next((m for m in all_metrics(runs) if m.name == name), None)


def samples(runs: list[CaseRun], spec: MetricSpec) -> list[float]:
    return [v for r in runs if (v := spec.extract(r)) is not None]


def aggregate(spec: MetricSpec, pairs: list[tuple[str, float]]) -> float:
    """The metric's value over (case_id, value) samples: see MetricSpec.per_case."""
    if spec.per_case is None:
        return fmean(v for _, v in pairs)
    by_case: dict[str, list[float]] = {}
    for case_id, v in pairs:
        by_case.setdefault(case_id, []).append(v)
    return sum(min(vs) for vs in by_case.values()) / len(by_case)


def summarize(runs: list[CaseRun]) -> dict[str, float]:
    """Every metric that has at least one sample, plus total equivalent cost."""
    out = {
        m.name: aggregate(m, pairs)
        for m in all_metrics(runs)
        if (pairs := [(r.case_id, v) for r in runs if (v := m.extract(r)) is not None])
    }
    if runs:
        out["cost_usd_total"] = sum(r.cost_usd for r in runs)
        out["runs"] = float(len(runs))
    return out
