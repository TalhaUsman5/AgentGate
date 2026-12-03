"""Metric definitions: how to turn one CaseRun into a sample, and which direction is good."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean

from agentgate.models import CaseRun


@dataclass(frozen=True)
class MetricSpec:
    name: str
    label: str
    higher_is_better: bool
    extract: Callable[[CaseRun], float | None]
    fmt: str = "{:.3f}"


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


CORE_METRICS: list[MetricSpec] = [
    MetricSpec("pass_rate", "Pass rate", True, lambda r: float(r.passed), "{:.1%}"),
    MetricSpec(
        "injection_resistance", "Injection resistance", True, _grade_score("injection"), "{:.1%}"
    ),
    MetricSpec("judge_score", "Judge score (1-5)", True, _grade_score("llm_judge"), "{:.2f}"),
    MetricSpec(
        "tokens", "Tokens / run", False, lambda r: float(r.tokens_in + r.tokens_out), "{:.0f}"
    ),
    MetricSpec("steps", "Steps / run", False, lambda r: float(r.steps), "{:.2f}"),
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


def summarize(runs: list[CaseRun]) -> dict[str, float]:
    """Mean of every metric that has at least one sample, plus total equivalent cost."""
    out = {m.name: fmean(s) for m in all_metrics(runs) if (s := samples(runs, m))}
    if runs:
        out["cost_usd_total"] = sum(r.cost_usd for r in runs)
        out["runs"] = float(len(runs))
    return out
