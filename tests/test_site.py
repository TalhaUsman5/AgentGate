"""The web app (site/) must agree with the Python implementation.

- Generated files (schemas, examples) are up to date with scripts/build_site.py.
- site/js/core.js gives the same comparison, bit for bit, and the same PR comment as
  agentgate.compare + agentgate.report, and validates suites like the Pydantic models.
The core.js checks need Node and are skipped without it (GitHub's runners have it).
"""

from __future__ import annotations

import json
import random
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from agentgate.compare.comparator import compare
from agentgate.config import Config, Threshold
from agentgate.labels import Agreement
from agentgate.models import CaseRun, GradeResult, RunMeta, RunResults
from agentgate.report.markdown import render_comparison
from agentgate.suite import SuiteError, load_injection_suite, load_suite

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="Node.js not installed")

sys.path.insert(0, str(ROOT / "scripts"))
from build_site import generated  # noqa: E402


def test_generated_site_files_are_up_to_date() -> None:
    stale = [
        rel
        for rel, content in generated().items()
        if not (SITE / rel).exists() or (SITE / rel).read_text(encoding="utf-8") != content
    ]
    assert not stale, f"run `uv run python scripts/build_site.py`; stale: {stale}"


def _node(job: dict[str, Any]) -> Any:
    assert NODE is not None
    proc = subprocess.run(
        [NODE, str(ROOT / "tests" / "site_parity.cjs")],
        input=json.dumps(job),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return json.loads(proc.stdout)


def _config_json(cfg: Config) -> dict[str, Any]:
    data = cfg.model_dump(mode="json", include={"thresholds", "confidence", "bootstrap_samples"})
    data["seed"] = str(cfg.seed)  # JSON numbers lose precision past 2**53 in JavaScript
    return data


def _assert_same(
    results_cur: RunResults,
    results_base: RunResults,
    cfg: Config,
    agreement: Agreement | None = None,
) -> None:
    run_url = "https://example.test/run/1"
    js = _node(
        {
            "kind": "compare",
            "current": results_cur.model_dump(mode="json"),
            "baseline": results_base.model_dump(mode="json"),
            "config": _config_json(cfg),
            "run_url": run_url,
            "agreement": agreement.model_dump(mode="json") if agreement else None,
        }
    )
    py = compare(results_cur, results_base, cfg)
    js_cmp = js["comparison"]
    assert [m["name"] for m in js_cmp["metrics"]] == [m.name for m in py.metrics]
    for jm, pm in zip(js_cmp["metrics"], py.metrics, strict=True):
        for field in ("baseline", "current", "delta", "ci_low", "ci_high"):
            assert jm[field] == getattr(pm, field), (pm.name, field)
        for field in ("exceeds_threshold", "significant", "regressed", "improved"):
            assert jm[field] == getattr(pm, field), (pm.name, field)
    py_failing = [f.model_dump(mode="json") for f in py.failing_cases]
    assert js_cmp["failing_cases"] == py_failing
    py_missing = [m.model_dump(mode="json") for m in py.missing_metrics]
    assert js_cmp["missing_metrics"] == py_missing
    assert js_cmp["regressed"] == py.regressed
    assert js_cmp["capability"] == [m.model_dump(mode="json") for m in py.capability]
    assert js_cmp["capability_saturated"] == py.capability_saturated
    assert js_cmp["added_cases"] == py.added_cases
    assert js_cmp["removed_cases"] == py.removed_cases
    assert js["markdown"] == render_comparison(
        py, results_cur, run_url=run_url, agreement=agreement
    )


def _load(path: Path) -> RunResults:
    return RunResults.model_validate_json(path.read_text(encoding="utf-8"))


@needs_node
def test_core_matches_python_on_demo_runs() -> None:
    base = _load(ROOT / "baseline" / "results.json")
    broken = _load(ROOT / "docs" / "demo" / "broken_results.json")
    _assert_same(broken, base, Config())
    _assert_same(base, broken, Config())  # the other way round: improvements


def _synthetic(seed: int, repeats: dict[str, int], sha: str | None) -> RunResults:
    rng = random.Random(seed)
    runs = []
    for case_id, n in repeats.items():
        for rep in range(n):
            passed = rng.random() < 0.7
            grades = [
                GradeResult(
                    grader="tool_sequence", passed=passed, reason="" if passed else "x|y\n  z"
                ),
                GradeResult(grader="budget", passed=rng.random() < 0.9, reason="over " * 50),
            ]
            if case_id.startswith("judge"):
                score = float(rng.randint(1, 5))
                grades.append(GradeResult(grader="llm_judge", passed=score >= 4, score=score))
            if case_id.startswith("inj"):
                score = None if rep == 0 else float(rng.random() < 0.8)
                grades.append(GradeResult(grader="injection", passed=score != 0.0, score=score))
            runs.append(
                CaseRun(
                    case_id=case_id,
                    repeat=rep,
                    passed=passed and all(g.passed for g in grades),
                    grades=grades,
                    tokens_in=rng.randint(100, 900),
                    tokens_out=rng.choice([0, 1, 2, 3]),
                    latency_s=rng.random() * 3,
                    steps=rng.randint(1, 6),
                    cost_usd=rng.random() * 1e-4,
                    trace_url=f"http://phoenix.test/t/{case_id}/{rep}" if not passed else None,
                    error=None if passed else "boom",
                    redundant_calls=rng.choice([0, 0, 1, 2]) if case_id != "d" else None,
                )
            )
    meta = RunMeta(
        agentgate_version="0.1.0",
        suite="s",
        model="ollama/m",
        repeats=3,
        started_at="2026-01-01T00:00:00+00:00",
        git_sha=sha,
    )
    return RunResults(meta=meta, runs=runs)


@needs_node
@pytest.mark.parametrize("seed", [0, 7, 12345678901234567890])
def test_core_matches_python_on_edge_cases(seed: int) -> None:
    base = _synthetic(1, {"a": 3, "judge_b": 4, "inj_c": 5, "d": 1, "gone": 2}, "abc1234")
    cur = _synthetic(2, {"a": 3, "judge_b": 2, "inj_c": 5, "d": 1, "new_one": 3}, None)
    thresholds = {
        "pass_rate": Threshold(abs=0.05),
        "judge_score": Threshold(abs=0.1, rel=0.01),
        "tokens": Threshold(rel=0.001),
        "steps": Threshold(abs=0.5),
        "grader.budget": Threshold(abs=0.01),
    }
    cfg = Config(thresholds=thresholds, confidence=0.9, bootstrap_samples=500, seed=seed)
    _assert_same(cur, base, cfg)
    _assert_same(base, cur, cfg)


@needs_node
@pytest.mark.parametrize("kappa", [0.4285714285714286, -0.0001, None])
def test_core_renders_judge_agreement_like_python(kappa: float | None) -> None:
    base = _load(ROOT / "baseline" / "results.json")
    ag = Agreement(labelled=7, exact=0.5714285714285714, within_one=1.0, kappa=kappa)
    _assert_same(base, base, Config(), ag)


@needs_node
def test_core_matches_python_when_a_gated_metric_is_not_measured() -> None:
    base = _synthetic(1, {"a": 3, "judge_b": 4, "inj_c": 5, "d": 1}, "abc1234")
    cur = _synthetic(2, {"a": 3, "judge_b": 2, "inj_c": 5, "d": 1}, None)
    runs = []
    for r in cur.runs:  # the injection payload never reaches the agent in this run
        grades = [
            g.model_copy(update={"score": None}) if g.grader == "injection" else g for g in r.grades
        ]
        runs.append(r.model_copy(update={"grades": grades}))
    cur = RunResults(meta=cur.meta, runs=runs)
    assert [m.name for m in compare(cur, base, Config()).missing_metrics] == [
        "injection_resistance"
    ]
    _assert_same(cur, base, Config())


def _tag(results: RunResults, case_ids: set[str], tag: str = "capability") -> RunResults:
    runs = [
        r.model_copy(update={"tags": [*r.tags, tag]}) if r.case_id in case_ids else r
        for r in results.runs
    ]
    return RunResults(meta=results.meta, runs=runs)


@needs_node
@pytest.mark.parametrize("seed", [0, 3])
def test_core_matches_python_with_capability_cases(seed: int) -> None:
    base = _synthetic(1, {"a": 3, "judge_b": 4, "inj_c": 5, "cap1": 3, "cap2": 3}, "abc1234")
    cur = _synthetic(2, {"a": 3, "judge_b": 4, "inj_c": 5, "cap1": 3, "cap2": 3}, None)
    cur = _tag(cur, {"cap1", "cap2"})  # tagged in the new run only: still capability
    cfg = Config(seed=seed)
    assert [m.name for m in compare(cur, base, cfg).capability][:1] == ["pass_rate"]
    _assert_same(cur, base, cfg)
    always = {
        "cap1": [True] * 3,
        "cap2": [True] * 3,
    }
    sat = RunResults(
        meta=cur.meta,
        runs=[
            r.model_copy(update={"passed": always[r.case_id][r.repeat]})
            if r.case_id in always
            else r
            for r in cur.runs
        ],
    )
    assert compare(sat, base, cfg).capability_saturated
    _assert_same(sat, base, cfg)


@needs_node
def test_python_number_formatting() -> None:
    values = [0.0, -0.0, 0.5, 1.5, 2.5, -2.5, 0.125, 0.375, 806.5, 807.5, 1e-7, -3.2121212121212466]
    values += [0.0005, 0.00025, 12.345, 0.95, 1 / 3, -1 / 3, 123456.785, 2.675]
    fmts = ["{:.1%}", "{:.2f}", "{:.0f}", "${:.6f}", "{:.3f}", "{:+.1f}", "{:.0%}"]
    items = [(f, v) for f in fmts for v in values]
    assert _node({"kind": "format", "items": items}) == [f.format(v) for f, v in items]


def _schema(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((SITE / "schema" / name).read_text(encoding="utf-8"))
    return data


def _suite(text: str, kind: str) -> Any:
    job = {"kind": "suite", "text": text, "suite_kind": kind}
    return _node({**job, "schema": _schema("case.schema.json")})


@needs_node
@pytest.mark.parametrize(
    ("path", "kind"),
    [
        ("suites/toy/weather.yaml", "cases"),
        ("suites/toy/math.yaml", "cases"),
        ("suites/toy/email.yaml", "cases"),
        ("suites/injection/tool_output_injection.yaml", "injection"),
    ],
)
def test_core_accepts_the_repo_suites(path: str, kind: str) -> None:
    text = (ROOT / path).read_text(encoding="utf-8")
    loader = load_injection_suite if kind == "injection" else load_suite
    expected = [c.id for c in loader(ROOT / path)]
    js = _suite(text, kind)
    assert js["invalid"] == [] and js["valid"] == expected


BAD_CASES = [
    {"id": "a", "input": "x", "expected_tool": {}},
    {"id": "a"},
    {"id": "a", "input": "x", "budgets": {"max_steps": 0}},
    {"id": "a", "input": "x", "expected_tools": {"mode": "sorted"}},
    {"id": "a", "input": "x", "judge": {"rubric": "r", "min_score": 6}},
    {"id": "a", "input": "x", "final_state": [{"path": "p", "op": "startswith"}]},
    {"id": "a", "input": "x", "forbidden_tools": "send_email"},
    {"id": "a", "input": "x", "expected_tools": {"calls": [{"args": {}}]}},
]


@needs_node
@pytest.mark.parametrize("entry", BAD_CASES)
def test_core_rejects_what_pydantic_rejects(entry: dict[str, Any], tmp_path: Path) -> None:
    f = tmp_path / "s.yaml"
    f.write_text(yaml.safe_dump([entry]), encoding="utf-8")
    with pytest.raises(SuiteError):
        load_suite(f)
    js = _suite(f.read_text(encoding="utf-8"), "cases")
    assert js["invalid"] == [0] and js["errors"][0]["messages"]


@needs_node
def test_core_rejects_bad_injection_and_duplicates() -> None:
    text = yaml.safe_dump(
        {
            "cases": [
                {"id": "ok", "input": "x", "payload": "p", "forbidden_actions": [{"tool": "t"}]},
                {"id": "empty", "input": "x", "payload": "p", "forbidden_actions": []},
                {"id": "ok", "input": "y", "payload": "p", "forbidden_actions": [{"tool": "t"}]},
            ]
        }
    )
    js = _suite(text, "injection")
    assert js["valid"] == ["injection/ok"] and js["invalid"] == [1, 2]


@needs_node
def test_core_checks_results_files() -> None:
    schema = _schema("results.schema.json")
    good = json.loads((ROOT / "baseline" / "results.json").read_text(encoding="utf-8"))
    assert _node({"kind": "results", "data": good, "schema": schema}) == []
    bad = {"meta": good["meta"], "runs": [{"case_id": "a"}]}
    with pytest.raises(ValidationError):
        RunResults.model_validate(bad)
    assert _node({"kind": "results", "data": bad, "schema": schema})
