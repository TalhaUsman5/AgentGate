"""Markdown PR comment."""

from __future__ import annotations

from agentgate.compare.comparator import Comparison, FailingCase, MetricComparison, MissingMetric
from agentgate.config import Threshold
from agentgate.labels import Agreement
from agentgate.metrics import all_metrics
from agentgate.models import RunMeta, RunResults

MARKER = "<!-- agentgate-report -->"
MAX_FAILING = 20
MAX_REASON = 160
VIEWER_URL = "https://talhausman5.github.io/AgentGate/app.html#transcripts"


def run_link(run_url: str) -> str:
    """Link to the CI run, and to where its full conversations can be read."""
    return (
        f"[CI run]({run_url}) · Read every conversation: download the `agentgate-results` "
        f"artifact and open `results.transcripts.json` in the [transcript viewer]({VIEWER_URL})."
    )


def _cell(text: str) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= MAX_REASON else text[: MAX_REASON - 1] + "…"


def fmt_value(fmt: str, value: float) -> str:
    return fmt.format(value)


def fmt_delta(fmt: str, value: float) -> str:
    if fmt.endswith("%}"):
        return f"{value * 100:+.1f} pts"
    body = fmt_value(fmt, abs(value))
    return ("+" if value >= 0 else "-") + body


def fmt_threshold(fmt: str, t: Threshold | None) -> str:
    if t is None:
        return "—"
    parts = []
    if t.abs is not None:
        parts.append(fmt_delta(fmt, t.abs).lstrip("+"))
    if t.rel is not None:
        parts.append(f"{t.rel:.0%}")
    return " or ".join(parts)


def _status(m: MetricComparison) -> str:
    if m.regressed:
        return "❌ regressed"
    if m.improved:
        return "🟢 improved"
    if m.threshold is None:
        return "info"
    return "✅"


def metrics_table(cmp: Comparison) -> list[str]:
    pct = round(cmp.confidence * 100)
    lines = [
        f"| Metric | Baseline | Current | Δ | {pct}% CI of Δ | Gate threshold | |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for m in cmp.metrics:
        if m.name.startswith("grader."):
            continue
        ci = f"[{fmt_delta(m.fmt, m.ci_low)}, {fmt_delta(m.fmt, m.ci_high)}]"
        lines.append(
            f"| {m.label} | {fmt_value(m.fmt, m.baseline)} | {fmt_value(m.fmt, m.current)} | "
            f"{fmt_delta(m.fmt, m.delta)} | {ci} | {fmt_threshold(m.fmt, m.threshold)} | "
            f"{_status(m)} |"
        )
    for mm in cmp.missing_metrics:
        lines.append(
            f"| {mm.label} | {fmt_value(mm.fmt, mm.baseline)} | — | — | — | "
            f"{fmt_threshold(mm.fmt, mm.threshold)} | ❌ not measured |"
        )
    return lines


def _missing_note(missing: list[MissingMetric]) -> str:
    names = ", ".join(f"**{m.label}** ({m.baseline_samples} baseline samples)" for m in missing)
    return (
        f"Not measured in this run: {names}. A gated metric that stops being measured fails "
        "the gate, because a change that disables a check is not a pass."
    )


def grader_table(cmp: Comparison) -> list[str]:
    rows = [m for m in cmp.metrics if m.name.startswith("grader.")]
    if not rows:
        return []
    lines = [
        "<details><summary>Pass rate by grader</summary>",
        "",
        "| Grader | Baseline | Current | Δ |",
        "|---|---:|---:|---:|",
    ]
    for m in rows:
        lines.append(
            f"| {m.name.removeprefix('grader.')} | {m.baseline:.1%} | {m.current:.1%} | "
            f"{fmt_delta(m.fmt, m.delta)} |"
        )
    return [*lines, "", "</details>"]


def capability_table(cmp: Comparison) -> list[str]:
    if not cmp.capability:
        return []
    pct = round(cmp.confidence * 100)
    lines = [
        "### Capability cases (not gated)",
        "",
        f"| Metric | Baseline | Current | Δ | {pct}% CI of Δ |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in cmp.capability:
        ci = f"[{fmt_delta(m.fmt, m.ci_low)}, {fmt_delta(m.fmt, m.ci_high)}]"
        lines.append(
            f"| {m.label} | {fmt_value(m.fmt, m.baseline)} | {fmt_value(m.fmt, m.current)} | "
            f"{fmt_delta(m.fmt, m.delta)} | {ci} |"
        )
    if cmp.capability_saturated:
        rate = next(m.current for m in cmp.capability if m.name == "pass_rate")
        lines += [
            "",
            f"⚠️ Capability pass rate is {rate:.1%}: these cases are saturated and no longer "
            "measure progress. Move them to the regression suite and add harder ones.",
        ]
    return [*lines, ""]


def failing_table(cases: list[FailingCase]) -> list[str]:
    if not cases:
        return ["No failing cases. 🎉"]
    lines = [
        f"### Failing cases ({len(cases)})",
        "",
        "| Case | Failed runs | Graders | First failure | Trace |",
        "|---|---:|---|---|---|",
    ]
    for f in cases[:MAX_FAILING]:
        name = f"`{f.case_id}`" + (" 🆕" if f.new else "")
        trace = f"[trace]({f.trace_url})" if f.trace_url else "—"
        lines.append(
            f"| {name} | {f.failed_runs}/{f.total_runs} | {', '.join(f.graders)} | "
            f"{_cell(f.reason)} | {trace} |"
        )
    if len(cases) > MAX_FAILING:
        lines.append(f"\n…and {len(cases) - MAX_FAILING} more in results.json.")
    lines.append("\n🆕 = passed every baseline run.")
    return lines


def judge_lines(has_judge: bool, ag: Agreement | None) -> list[str]:
    """How far to trust the judge: its agreement with human scores, or a nudge to measure it."""
    if not has_judge:
        return []
    if ag is None:
        return [
            "<sub>No human scores to check the LLM judge against yet: score its answers with "
            "`agentgate label` and point `judge_labels` in agentgate.yaml at that file.</sub>",
            "",
        ]
    kappa = "n/a" if ag.kappa is None else fmt_value("{:.2f}", ag.kappa)
    return [
        f"Judge vs human scores on {ag.labelled} labelled answers: exact "
        f"{fmt_value('{:.1%}', ag.exact)}, within one point {fmt_value('{:.1%}', ag.within_one)}, "
        f"weighted κ {kappa}.",
        "",
    ]


def _meta_line(base: RunMeta | None, cur: RunMeta, runs: int) -> str:
    sha = f" @ `{cur.git_sha}`" if cur.git_sha else ""
    line = (
        f"Model `{cur.model}`{sha} · {runs} runs ({cur.repeats} per case) · "
        f"cost priced as `{cur.price_model}` (equivalent USD)"
    )
    if base is not None:
        bsha = f" @ `{base.git_sha}`" if base.git_sha else ""
        line += f" · baseline `{base.model}`{bsha}"
    return line


def render_comparison(
    cmp: Comparison,
    current: RunResults,
    run_url: str | None = None,
    agreement: Agreement | None = None,
) -> str:
    head = (
        "## ❌ AgentGate: regression detected"
        if cmp.regressed
        else "## ✅ AgentGate: no regressions"
    )
    lines = [
        MARKER,
        head,
        "",
        _meta_line(cmp.baseline_meta, cmp.current_meta, len(current.runs)),
        "",
    ]
    if cmp.regressions:
        names = ", ".join(f"**{m.label}**" for m in cmp.regressions)
        lines += [
            f"Regressed: {names}. A metric fails the gate only when its drop exceeds the "
            "threshold and the confidence interval excludes no change.",
            "",
        ]
    if cmp.missing_metrics:
        lines += [_missing_note(cmp.missing_metrics), ""]
    lines += [
        *metrics_table(cmp),
        "",
        "<sub>Wall time is informational: LLM calls served from the disk cache take ~0 s.</sub>",
        "",
        *judge_lines(any(m.name == "judge_score" for m in cmp.metrics), agreement),
        *grader_table(cmp),
        "",
        *capability_table(cmp),
        *failing_table(cmp.failing_cases),
    ]
    if cmp.added_cases or cmp.removed_cases:
        lines += [
            "",
            f"Not compared (only in one run): added {cmp.added_cases or 'none'}, "
            f"removed {cmp.removed_cases or 'none'}.",
        ]
    if run_url:
        lines += ["", run_link(run_url)]
    return "\n".join(lines) + "\n"


def render_results(
    results: RunResults, run_url: str | None = None, agreement: Agreement | None = None
) -> str:
    """Report for a run without a baseline."""
    from agentgate.compare.comparator import failing_cases

    lines = [
        MARKER,
        "## AgentGate results",
        "",
        _meta_line(None, results.meta, len(results.runs)),
        "",
        "| Metric | Value |",
        "|---|---:|",
    ]
    for spec in all_metrics(results.runs):
        if spec.name in results.metrics and not spec.name.startswith("grader."):
            lines.append(f"| {spec.label} | {fmt_value(spec.fmt, results.metrics[spec.name])} |")
    has_judge = any(g.grader == "llm_judge" for r in results.runs for g in r.grades)
    lines += ["", *judge_lines(has_judge, agreement)]
    lines += failing_table(failing_cases(results.runs, []))
    if run_url:
        lines += ["", run_link(run_url)]
    return "\n".join(lines) + "\n"
