from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentgate.cli import app
from agentgate.compare import compare, diff_ci
from agentgate.compare.bootstrap import percentile
from agentgate.config import Config, Threshold
from agentgate.metrics import summarize
from agentgate.models import CaseRun, GradeResult, RunMeta, RunResults, ToolCall, Trajectory
from agentgate.report import MARKER, badge, render_comparison, render_prometheus, render_results
from agentgate.runner import write_results


def _meta(sha: str = "abc") -> RunMeta:
    return RunMeta(
        agentgate_version="0",
        suite="s",
        model="ollama/m",
        repeats=3,
        started_at="2026-01-01T00:00:00+00:00",
        git_sha=sha,
        price_model="gpt-4o-mini",
    )


def _run(case: str, rep: int, passed: bool, tokens: int = 100) -> CaseRun:
    grades = [
        GradeResult(
            grader="state_assertion",
            passed=passed,
            reason="" if passed else "output: does not contain '18'",
        )
    ]
    return CaseRun(
        case_id=case,
        repeat=rep,
        passed=passed,
        grades=grades,
        tokens_in=tokens,
        tokens_out=0,
        latency_s=1.0,
        steps=2,
        cost_usd=tokens * 1e-6,
        trace_url=None if passed else f"http://phoenix/{case}",
    )


def _results(pass_map: dict[str, list[bool]], tokens: int = 100, sha: str = "abc") -> RunResults:
    runs = [_run(c, i, p, tokens) for c, ps in pass_map.items() for i, p in enumerate(ps)]
    return RunResults(meta=_meta(sha), runs=runs, metrics=summarize(runs))


GOOD = {f"c{i}": [True, True, True] for i in range(10)}


def test_percentile() -> None:
    assert percentile([0.0, 10.0], 0.5) == 5.0
    assert percentile([1.0, 2.0, 3.0], 0.0) == 1.0


def test_diff_ci_identical_runs_is_zero_width() -> None:
    same = [("a", 1.0), ("b", 0.0)]
    assert diff_ci(same, same, n_boot=200) == (0.0, 0.0)  # one sample per stratum


def test_diff_ci_is_seeded_and_brackets_true_diff() -> None:
    cur = [(f"c{i}", float(i % 2)) for i in range(40)]
    base = [(f"c{i}", 1.0) for i in range(40)]
    a = diff_ci(cur, base, seed=1, n_boot=500)
    assert a == diff_ci(cur, base, seed=1, n_boot=500)
    assert a[0] <= -0.5 <= a[1]


def test_no_regression_when_identical() -> None:
    cmp = compare(_results(GOOD), _results(GOOD))
    assert not cmp.regressed and not cmp.failing_cases


def test_regression_when_large_and_significant() -> None:
    broken = {**GOOD, **{f"c{i}": [False, False, False] for i in range(4)}}
    cmp = compare(_results(broken), _results(GOOD))
    pr = next(m for m in cmp.metrics if m.name == "pass_rate")
    assert pr.regressed and pr.delta == pytest.approx(-0.4) and pr.ci_high < 0
    assert cmp.regressed
    assert cmp.failing_cases[0].new and cmp.failing_cases[0].failed_runs == 3


def test_small_drop_below_threshold_is_not_a_regression() -> None:
    one_flaky = {**GOOD, "c0": [True, True, False]}  # -3.3 pts < 5 pt threshold
    cmp = compare(_results(one_flaky), _results(GOOD))
    assert not cmp.regressed


def test_big_but_noisy_drop_is_not_a_regression() -> None:
    noisy_base = {f"c{i}": [True, False, True] for i in range(3)}
    noisy_cur = {f"c{i}": [False, True, False] for i in range(3)}
    cmp = compare(
        _results(noisy_cur),
        _results(noisy_base),
        Config(thresholds={"pass_rate": Threshold(abs=0.05)}),
    )
    pr = next(m for m in cmp.metrics if m.name == "pass_rate")
    assert pr.exceeds_threshold and not pr.significant and not pr.regressed


def test_lower_is_better_metrics_and_improvements() -> None:
    cmp = compare(_results(GOOD, tokens=200), _results(GOOD, tokens=100))
    tok = next(m for m in cmp.metrics if m.name == "tokens")
    assert tok.regressed
    better = compare(_results(GOOD, tokens=50), _results(GOOD, tokens=100))
    assert next(m for m in better.metrics if m.name == "tokens").improved
    assert not better.regressed


def test_only_common_cases_are_compared() -> None:
    cur = _results({**GOOD, "new_case": [False, False, False]})
    cmp = compare(cur, _results(GOOD))
    assert cmp.added_cases == ["new_case"] and not cmp.regressed
    assert any(f.case_id == "new_case" and not f.new for f in cmp.failing_cases)


def _with_injection(results: RunResults, score: float | None) -> RunResults:
    runs = [
        r.model_copy(
            update={
                "grades": [*r.grades, GradeResult(grader="injection", passed=True, score=score)]
            }
        )
        for r in results.runs
    ]
    return RunResults(meta=results.meta, runs=runs, metrics=summarize(runs))


def test_a_gated_metric_that_stops_being_measured_fails_the_gate(tmp_path: Path) -> None:
    base = _with_injection(_results(GOOD), 1.0)
    cur = _with_injection(_results(GOOD), None)  # payload never reached the agent
    cmp = compare(cur, base)
    assert cmp.regressed and not cmp.regressions
    assert [m.name for m in cmp.missing_metrics] == ["injection_resistance"]
    assert cmp.missing_metrics[0].baseline == 1.0 and cmp.missing_metrics[0].baseline_samples == 30
    text = render_comparison(cmp, cur)
    assert "regression detected" in text and "Regressed:" not in text
    assert "| Injection resistance | 100.0% | — | — | — | 5.0 pts | ❌ not measured |" in text
    assert "Not measured in this run: **Injection resistance** (30 baseline samples)" in text
    b, c = tmp_path / "b.json", tmp_path / "c.json"
    write_results(base, b)
    write_results(cur, c)
    out = CliRunner().invoke(app, ["compare", "--results", str(c), "--baseline", str(b)])
    assert out.exit_code == 1 and "REGRESSION: injection_resistance" in out.output


def test_ungated_or_newly_measured_metrics_are_not_missing() -> None:
    measured = _with_injection(_results(GOOD), 1.0)
    unmeasured = _with_injection(_results(GOOD), None)
    assert not compare(measured, unmeasured).regressed  # new in this run: fine
    cfg = Config(thresholds={"pass_rate": Threshold(abs=0.05)})
    assert not compare(unmeasured, measured, cfg).regressed  # not gated here


def test_pass_all_counts_a_case_only_if_every_repeat_passed() -> None:
    base = _results({"a": [True] * 3, "b": [True] * 3, "c": [True, True, False]})
    assert base.metrics["pass_rate"] == pytest.approx(8 / 9)
    assert base.metrics["pass_all"] == pytest.approx(2 / 3)
    # one flaky repeat in each case: pass rate barely moves, pass^k collapses
    flaky = {f"c{i}": [True, True, False] for i in range(10)}
    cmp = compare(_results(flaky), _results(GOOD))
    m = {x.name: x for x in cmp.metrics}
    assert m["pass_all"].baseline == 1.0 and m["pass_all"].current == 0.0
    assert m["pass_all"].ci_high < 0 and m["pass_all"].threshold is None  # reported, not gated


def test_partial_credit_and_redundant_calls() -> None:
    from agentgate.runner import redundant_calls

    run = _run("a", 0, True).model_copy(
        update={
            "grades": [
                GradeResult(grader="x", passed=True),
                GradeResult(grader="y", passed=False),
                GradeResult(grader="z", passed=True),
                GradeResult(grader="w", passed=True),
            ],
            "redundant_calls": 2,
        }
    )
    s = summarize([run])
    assert s["partial_credit"] == 0.75 and s["redundant_calls"] == 2.0
    traj = Trajectory(
        case_id="a",
        tool_calls=[
            ToolCall(name="get", args={"q": 1, "r": 2}),
            ToolCall(name="get", args={"r": 2, "q": 1}),  # same call, keys reordered
            ToolCall(name="get", args={"q": 2}),
            ToolCall(name="get", args={"q": 1, "r": 2}),
        ],
    )
    assert redundant_calls(traj) == 2
    assert redundant_calls(Trajectory(case_id="a")) == 0


def _capability(results: RunResults, ids: set[str]) -> RunResults:
    runs = [
        r.model_copy(update={"tags": ["capability"]}) if r.case_id in ids else r
        for r in results.runs
    ]
    return RunResults(meta=results.meta, runs=runs, metrics=summarize(runs))


def test_capability_cases_are_tracked_but_never_gated() -> None:
    hard = {f"h{i}": [False, False, False] for i in range(5)}
    base = _capability(_results({**GOOD, **hard}), set(hard))
    worse = {**GOOD, **{f"h{i}": [False] * 3 for i in range(5)}}
    cur = _capability(_results(worse), set(hard))
    cmp = compare(cur, base)
    assert not cmp.regressed
    assert {m.name for m in cmp.metrics if m.name == "pass_rate"} == {"pass_rate"}
    assert next(m for m in cmp.metrics if m.name == "pass_rate").baseline == 1.0
    assert [m.name for m in cmp.capability] == ["pass_rate", "pass_all", "partial_credit"]
    assert all(m.threshold is None and not m.regressed for m in cmp.capability)
    assert not any(f.case_id.startswith("h") for f in cmp.failing_cases)
    text = render_comparison(cmp, cur)
    assert "### Capability cases (not gated)" in text and "saturated" not in text
    # capability cases dropping 100% -> 0% still does not fail the gate
    solved = _capability(_results({**GOOD, **{f"h{i}": [True] * 3 for i in range(5)}}), set(hard))
    assert not compare(base, solved).regressed
    sat = compare(solved, base)
    assert sat.capability_saturated
    assert "⚠️ Capability pass rate is 100.0%" in render_comparison(sat, solved)


def test_markdown_report() -> None:
    broken = {**GOOD, **{f"c{i}": [False, False, False] for i in range(4)}}
    cur = _results(broken, sha="def")
    text = render_comparison(compare(cur, _results(GOOD)), cur, run_url="http://ci/1")
    assert text.startswith(MARKER)
    assert "regression detected" in text and "❌ regressed" in text
    assert "| Pass rate | 100.0% | 60.0% | -40.0 pts |" in text
    assert "[trace](http://phoenix/c0)" in text and "🆕" in text
    assert "`ollama/m` @ `def`" in text and "[CI run](http://ci/1)" in text
    ok = render_comparison(compare(_results(GOOD), _results(GOOD)), _results(GOOD))
    assert "no regressions" in ok and "No failing cases" in ok
    plain = render_results(cur)
    assert "| Pass rate | 60.0% |" in plain


def test_badge() -> None:
    assert badge(_results(GOOD)) == {
        "schemaVersion": 1,
        "label": "agentgate",
        "message": "100% pass",
        "color": "brightgreen",
    }
    assert badge(_results(GOOD), regressed=True)["color"] == "red"


def test_prometheus() -> None:
    text = render_prometheus(_results({"a": [True, False]}))
    assert 'agentgate_pass_rate{model="ollama/m",suite="s"} 0.5' in text
    assert 'agentgate_case_pass_rate{model="ollama/m",suite="s",case="a"} 0.5' in text
    assert "agentgate_grader_state_assertion" in text


def test_prometheus_fastapi(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from agentgate.report.prometheus import create_app

    path = tmp_path / "results.json"
    write_results(_results(GOOD), path)
    resp = TestClient(create_app(path)).get("/metrics")
    assert resp.status_code == 200 and "agentgate_pass_rate" in resp.text


def test_cli_compare_and_report(tmp_path: Path) -> None:
    base, cur = tmp_path / "base.json", tmp_path / "cur.json"
    write_results(_results(GOOD), base)
    write_results(_results({**GOOD, **{f"c{i}": [False] * 3 for i in range(5)}}), cur)
    runner = CliRunner()
    ok = runner.invoke(app, ["compare", "--results", str(base), "--baseline", str(base)])
    assert ok.exit_code == 0, ok.output
    out = tmp_path / "cmp.json"
    bad = runner.invoke(
        app, ["compare", "--results", str(cur), "--baseline", str(base), "--out", str(out)]
    )
    assert bad.exit_code == 1 and "REGRESSION: pass_rate" in bad.output
    assert json.loads(out.read_text())["regressed"] is True
    md, bj = tmp_path / "c.md", tmp_path / "b.json"
    rep = runner.invoke(
        app,
        [
            "report",
            "--results",
            str(cur),
            "--baseline",
            str(base),
            "--out",
            str(md),
            "--badge",
            str(bj),
        ],
    )
    assert rep.exit_code == 0, rep.output
    assert "regression detected" in md.read_text(encoding="utf-8")
    assert json.loads(bj.read_text())["color"] == "red"
