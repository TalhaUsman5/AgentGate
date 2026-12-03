"""Compare a run against a baseline.

A gated metric regresses only if BOTH hold:
1. the change in the bad direction exceeds the metric's threshold, and
2. the bootstrap CI of (current - baseline) excludes zero, i.e. excludes the baseline value.
Metrics without a threshold are reported but never fail the gate. Only cases present in
both runs are compared, so adding or removing cases does not move the metrics.
"""

from __future__ import annotations

from collections import defaultdict

from pydantic import BaseModel, Field

from agentgate.compare.bootstrap import Sample, diff_ci, mean
from agentgate.config import Config, Threshold
from agentgate.metrics import MetricSpec, all_metrics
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


class Comparison(BaseModel):
    baseline_meta: RunMeta
    current_meta: RunMeta
    metrics: list[MetricComparison]
    failing_cases: list[FailingCase] = Field(default_factory=list)
    added_cases: list[str] = Field(default_factory=list)
    removed_cases: list[str] = Field(default_factory=list)
    confidence: float = 0.95

    @property
    def regressed(self) -> bool:
        return any(m.regressed for m in self.metrics)

    @property
    def regressions(self) -> list[MetricComparison]:
        return [m for m in self.metrics if m.regressed]


def _samples(runs: list[CaseRun], spec: MetricSpec) -> list[Sample]:
    return [(r.case_id, v) for r in runs if (v := spec.extract(r)) is not None]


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
    b, c = mean(bs), mean(cs)
    lo, hi = diff_ci(cs, bs, n_boot=cfg.bootstrap_samples, confidence=cfg.confidence, seed=cfg.seed)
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
    cur = [r for r in current.runs if r.case_id in common]
    base = [r for r in baseline.runs if r.case_id in common]
    metrics = [m for spec in all_metrics(cur + base) if (m := compare_metric(spec, cur, base, cfg))]
    return Comparison(
        baseline_meta=baseline.meta,
        current_meta=current.meta,
        metrics=metrics,
        failing_cases=failing_cases(current.runs, base),
        added_cases=sorted(cur_ids - base_ids),
        removed_cases=sorted(base_ids - cur_ids),
        confidence=cfg.confidence,
    )
