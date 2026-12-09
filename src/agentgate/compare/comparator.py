"""Compare a run against a baseline.

A gated metric regresses only if BOTH hold:
1. the change in the bad direction exceeds the metric's threshold, and
2. the bootstrap CI of (current - baseline) excludes zero, i.e. excludes the baseline value.
Metrics without a threshold are reported but never fail the gate. Only cases present in
both runs are compared, so adding or removing cases does not move the metrics.

Cases tagged `capability` are excluded from the gate: they are tracked separately as a
trend (pass rate, pass^k, partial credit), with a warning once they saturate.

A gated metric the baseline measured but the current run did not (for example, injection
resistance when no payload reached the agent) also fails the gate: a change that stops a
check from running must not pass as "no regression".
"""

from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel, Field

from agentgate.compare.bootstrap import Sample, diff_ci, mean
from agentgate.config import Config, Threshold
from agentgate.metrics import MetricSpec, aggregate, all_metrics
from agentgate.models import CaseRun, RunMeta, RunResults


class MetricComparison(BaseModel):
    name: str
    label: str
    fmt: str
    higher_is_better: bool
    baseline: float
    current: float
    delta: float
    ci_low: float
    ci_high: float
    threshold: Threshold | None = None
    exceeds_threshold: bool = False
    significant: bool = False
    regressed: bool = False
    improved: bool = False


class FailingCase(BaseModel):
    case_id: str
    failed_runs: int
    total_runs: int
    graders: list[str]
    reason: str
    trace_url: str | None = None
    new: bool = False
    """Passed every baseline repeat but fails now."""


class MissingMetric(BaseModel):
    """A gated metric with baseline samples but none in the current run."""

    name: str
    label: str
    fmt: str
    baseline: float
    baseline_samples: int
    threshold: Threshold | None = None


CAPABILITY = "capability"
CAPABILITY_METRICS = ("pass_rate", "pass_all", "partial_credit")
SATURATED = 0.95


class Comparison(BaseModel):
    baseline_meta: RunMeta
    current_meta: RunMeta
    metrics: list[MetricComparison]
    missing_metrics: list[MissingMetric] = Field(default_factory=list)
    capability: list[MetricComparison] = Field(default_factory=list)
    """Ungated metrics over capability cases."""
    capability_saturated: bool = False
    """The capability pass rate reached SATURATED: those cases no longer measure progress."""
    failing_cases: list[FailingCase] = Field(default_factory=list)
    added_cases: list[str] = Field(default_factory=list)
    removed_cases: list[str] = Field(default_factory=list)
    confidence: float = 0.95

    @property
    def regressed(self) -> bool:
        return any(m.regressed for m in self.metrics) or bool(self.missing_metrics)

    @property
    def regressions(self) -> list[MetricComparison]:
        return [m for m in self.metrics if m.regressed]


def _samples(runs: list[CaseRun], spec: MetricSpec) -> list[Sample]:
    return [(r.case_id, v) for r in runs if (v := spec.extract(r)) is not None]


def _value(spec: MetricSpec, samples: list[Sample]) -> float:
    return mean(samples) if spec.per_case is None else aggregate(spec, list(samples))


def exceeds(threshold: Threshold, worse_by: float, baseline: float) -> bool:
    if threshold.abs is not None and worse_by > threshold.abs:
        return True
    return threshold.rel is not None and worse_by > threshold.rel * abs(baseline)


def compare_metric(
    spec: MetricSpec, cur: list[CaseRun], base: list[CaseRun], cfg: Config
) -> MetricComparison | None:
    cs, bs = _samples(cur, spec), _samples(base, spec)
    if not cs or not bs:
        return None
    b, c = _value(spec, bs), _value(spec, cs)
    lo, hi = diff_ci(
        cs,
        bs,
        n_boot=cfg.bootstrap_samples,
        confidence=cfg.confidence,
        seed=cfg.seed,
        case_stat=min if spec.per_case == "min" else None,
    )
    sign = 1 if spec.higher_is_better else -1
    worse_by = sign * (b - c)
    threshold = cfg.thresholds.get(spec.name)
    # CI excludes zero on the "worse" side / the "better" side
    worse_sig = hi < 0 if spec.higher_is_better else lo > 0
    better_sig = lo > 0 if spec.higher_is_better else hi < 0
    over = threshold is not None and exceeds(threshold, worse_by, b)
    return MetricComparison(
        name=spec.name,
        label=spec.label,
        fmt=spec.fmt,
        higher_is_better=spec.higher_is_better,
        baseline=b,
        current=c,
        delta=c - b,
        ci_low=lo,
        ci_high=hi,
        threshold=threshold,
        exceeds_threshold=over,
        significant=worse_sig or better_sig,
        regressed=over and worse_sig,
        improved=better_sig and threshold is not None and exceeds(threshold, -worse_by, b),
    )


def missing_metric(
    spec: MetricSpec, cur: list[CaseRun], base: list[CaseRun], cfg: Config
) -> MissingMetric | None:
    threshold = cfg.thresholds.get(spec.name)
    bs = _samples(base, spec)
    if threshold is None or not bs or _samples(cur, spec):
        return None
    return MissingMetric(
        name=spec.name,
        label=spec.label,
        fmt=spec.fmt,
        baseline=_value(spec, bs),
        baseline_samples=len(bs),
        threshold=threshold,
    )


def failing_cases(cur: list[CaseRun], base: list[CaseRun]) -> list[FailingCase]:
    by_case: dict[str, list[CaseRun]] = defaultdict(list)
    for r in cur:
        by_case[r.case_id].append(r)
    base_ok: defaultdict[str, bool] = defaultdict(lambda: True)
    for r in base:
        base_ok[r.case_id] = base_ok[r.case_id] and r.passed
    base_ids = {r.case_id for r in base}
    out = []
    for case_id, runs in by_case.items():
        failed = [r for r in runs if not r.passed]
        if not failed:
            continue
        first = failed[0]
        bad = [g for g in first.grades if not g.passed]
        out.append(
            FailingCase(
                case_id=case_id,
                failed_runs=len(failed),
                total_runs=len(runs),
                graders=sorted({g.grader for r in failed for g in r.grades if not g.passed}),
                reason="; ".join(g.reason for g in bad if g.reason) or (first.error or ""),
                trace_url=first.trace_url,
                new=case_id in base_ids and base_ok[case_id],
            )
        )
    return sorted(out, key=lambda f: (not f.new, -f.failed_runs / f.total_runs, f.case_id))


def compare(current: RunResults, baseline: RunResults, cfg: Config | None = None) -> Comparison:
    cfg = cfg or Config()
    cur_ids = {r.case_id for r in current.runs}
    base_ids = {r.case_id for r in baseline.runs}
    common = cur_ids & base_ids
    capability = {r.case_id for r in [*current.runs, *baseline.runs] if CAPABILITY in r.tags}
    cur = [r for r in current.runs if r.case_id in common - capability]
    base = [r for r in baseline.runs if r.case_id in common - capability]
    cap_cur = [r for r in current.runs if r.case_id in common & capability]
    cap_base = [r for r in baseline.runs if r.case_id in common & capability]
    ungated = cfg.model_copy(update={"thresholds": {}})
    cap = [
        m
        for spec in all_metrics(cap_cur + cap_base)
        if spec.name in CAPABILITY_METRICS
        and (m := compare_metric(spec, cap_cur, cap_base, ungated))
    ]
    cap_rate = next((m.current for m in cap if m.name == "pass_rate"), None)
    specs = all_metrics(cur + base)
    metrics = [m for spec in specs if (m := compare_metric(spec, cur, base, cfg))]
    missing = [mm for spec in specs if (mm := missing_metric(spec, cur, base, cfg))]
    return Comparison(
        baseline_meta=baseline.meta,
        current_meta=current.meta,
        metrics=metrics,
        missing_metrics=missing,
        capability=cap,
        capability_saturated=cap_rate is not None and cap_rate >= SATURATED,
        failing_cases=failing_cases([r for r in current.runs if r.case_id not in capability], base),
        added_cases=sorted(cur_ids - base_ids),
        removed_cases=sorted(base_ids - cur_ids),
        confidence=cfg.confidence,
    )
