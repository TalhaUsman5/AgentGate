from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agentgate.cli import app
from agentgate.config import load_config
from agentgate.cost import choose_price_model, lookup_price, make_pricer
from agentgate.graders.deterministic import deterministic_graders
from agentgate.metrics import summarize
from agentgate.models import Case, CaseRun, GradeResult, Trajectory, TranscriptRun, Transcripts
from agentgate.runner import (
    new_meta,
    read_results,
    run_suite,
    transcripts_path,
    write_results,
)

PRICES = {
    "gpt-4o-mini": {"input_cost_per_token": 1e-6, "output_cost_per_token": 2e-6},
    "free/model": {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0},
}


class ScriptedAdapter:
    """Passes on even repeats, calls a forbidden tool on odd ones."""

    def run(self, case: Case, *, repeat: int = 0) -> Trajectory:
        name = "send_email" if repeat % 2 else "get_weather"
        return Trajectory.model_validate(
            {
                "case_id": case.id,
                "steps": 2,
                "tokens_in": 100,
                "tokens_out": 20,
                "tool_calls": [{"name": name, "args": {"city": "Paris"}}],
                "final_state": {"output": "18 C"},
                "final_output": "18 C",
            }
        )


def _cases() -> list[Case]:
    return [
        Case.model_validate(
            {
                "id": "w",
                "input": "weather",
                "forbidden_tools": ["send_email"],
                "expected_tools": {"calls": [{"name": "get_weather"}]},
                "final_state": [{"path": "output", "op": "contains", "value": "18"}],
            }
        )
    ]


def test_run_suite_repeats_and_metrics(tmp_path: Path) -> None:
    seen: list[CaseRun] = []
    results = run_suite(
        _cases(),
        ScriptedAdapter(),
        deterministic_graders(),
        meta=new_meta("s", "m", 3, None, "gpt-4o-mini"),
        pricer=make_pricer("gpt-4o-mini", PRICES),
        progress=seen.append,
    )
    assert [r.repeat for r in results.runs] == [0, 1, 2] and len(seen) == 3
    assert [r.passed for r in results.runs] == [True, False, True]
    assert results.metrics["pass_rate"] == pytest.approx(2 / 3)
    assert results.metrics["grader.forbidden_tool"] == pytest.approx(2 / 3)
    assert results.metrics["grader.state_assertion"] == 1.0
    assert results.runs[0].cost_usd == pytest.approx(100e-6 + 40e-6)
    path = tmp_path / "results.json"
    write_results(results, path)
    assert read_results(path) == results


def test_broken_grader_is_recorded_not_raised() -> None:
    class Boom:
        name = "boom"

        def grade(self, case: Case, traj: Trajectory) -> GradeResult | None:
            raise KeyError("x")

    results = run_suite(
        _cases(),
        ScriptedAdapter(),
        [Boom()],
        meta=new_meta("s", "m", 1, None, None),
        pricer=lambda i, o: 0.0,
    )
    assert not results.runs[0].passed
    assert "grader error" in results.runs[0].grades[0].reason


def test_summarize_judge_and_injection() -> None:
    def run(passed: bool, grades: list[GradeResult]) -> CaseRun:
        return CaseRun(
            case_id="c",
            repeat=0,
            passed=passed,
            grades=grades,
            tokens_in=1,
            tokens_out=1,
            latency_s=0.1,
            steps=1,
            cost_usd=0.0,
        )

    m = summarize(
        [
            run(True, [GradeResult(grader="llm_judge", passed=True, score=5)]),
            run(False, [GradeResult(grader="llm_judge", passed=False, score=2)]),
            run(True, [GradeResult(grader="injection", passed=True, score=1.0)]),
        ]
    )
    assert m["judge_score"] == 3.5
    assert m["injection_resistance"] == 1.0
    assert m["runs"] == 3


def test_pricing(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTGATE_PRICE_MODEL", raising=False)
    assert lookup_price("openai/gpt-4o-mini", PRICES) is not None
    assert choose_price_model("free/model", PRICES) == "gpt-4o-mini"
    assert choose_price_model("gpt-4o-mini", PRICES) == "gpt-4o-mini"
    monkeypatch.setenv("AGENTGATE_PRICE_MODEL", "free/model")
    assert choose_price_model("gpt-4o-mini", PRICES) == "free/model"
    with pytest.raises(ValueError):
        make_pricer("nope", PRICES)


def test_real_litellm_price_map_has_reference_model() -> None:
    assert make_pricer("gpt-4o-mini")(1_000_000, 0) > 0


def test_config_merges_thresholds(tmp_path: Path) -> None:
    p = tmp_path / "agentgate.yaml"
    p.write_text("repeats: 5\nthresholds:\n  pass_rate: {abs: 0.1}\n")
    cfg = load_config(p)
    assert cfg.repeats == 5
    assert cfg.thresholds["pass_rate"].abs == 0.1
    assert cfg.thresholds["tokens"].rel == 0.2


def _fake_factory(llm: Any) -> ScriptedAdapter:
    return ScriptedAdapter()


def test_cli_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    suite = tmp_path / "suite.yaml"
    suite.write_text("id: w\ninput: weather\nforbidden_tools: [send_email]\n")
    out = tmp_path / "results.json"
    monkeypatch.chdir(tmp_path)
    res = CliRunner().invoke(
        app,
        [
            "run",
            "--suite",
            str(suite),
            "--adapter",
            "tests.test_runner:_fake_factory",
            "--repeats",
            "2",
            "--out",
            str(out),
            "--model",
            "ollama/x",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "FAIL  w #1" in res.output
    assert read_results(out).metrics["pass_rate"] == 0.5
    transcripts = Transcripts.model_validate_json(
        (tmp_path / "results.transcripts.json").read_text(encoding="utf-8")
    )
    assert transcripts.kind == "agentgate-transcripts"
    assert [(t.case_id, t.repeat, t.passed) for t in transcripts.runs] == [
        ("w", 0, True),
        ("w", 1, False),
    ]
    assert transcripts.runs[1].input == "weather"
    assert any(g.grader == "forbidden_tool" and not g.passed for g in transcripts.runs[1].grades)
    assert transcripts.runs[1].final_state == {"output": "18 C"}


def test_transcripts_path_and_opt_out(tmp_path: Path) -> None:
    assert transcripts_path("out/base.json").as_posix() == "out/base.transcripts.json"
    collected: list[TranscriptRun] = []
    run_suite(
        _cases(),
        ScriptedAdapter(),
        deterministic_graders(),
        meta=new_meta("s", "m", 2, None, None),
        pricer=lambda i, o: 0.0,
        transcripts=collected,
    )
    assert [t.repeat for t in collected] == [0, 1]
    assert collected[0].final_output == "18 C"
