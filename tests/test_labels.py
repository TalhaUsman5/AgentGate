from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from agentgate.cli import app
from agentgate.compare.comparator import compare
from agentgate.config import Config
from agentgate.labels import (
    LabelRow,
    agreement,
    collect,
    read_labels,
    weighted_kappa,
    write_labels,
)
from agentgate.models import CaseRun, GradeResult, RunMeta, RunResults
from agentgate.report.markdown import render_comparison, render_results
from agentgate.runner import write_results

ZERO = {"tokens_in": 0, "tokens_out": 0, "latency_s": 0.0, "steps": 0, "cost_usd": 0.0}


def _results(*answers: tuple[str, str, float | None], sha: str = "abc") -> RunResults:
    runs = [
        CaseRun(
            **ZERO,
            case_id=case,
            repeat=i,
            passed=True,
            final_output=answer,
            grades=[GradeResult(grader="llm_judge", passed=True, score=score)],
        )
        for i, (case, answer, score) in enumerate(answers)
    ]
    meta = RunMeta(
        agentgate_version="0", suite="s", model="m", repeats=1, git_sha=sha, started_at="t"
    )
    return RunResults(meta=meta, runs=runs)


@pytest.mark.parametrize(
    ("pairs", "expected"),
    [
        ([(1, 1), (3, 3), (5, 5)], 1.0),
        ([(1, 2), (2, 1)], -1.0),  # worked by hand: observed 1/16, chance 1/32
        ([(5, 1), (5, 3), (5, 5)], 0.0),  # a judge that always says 5 carries no information
        ([(5, 5), (5, 5)], None),  # undefined: nothing varies
        ([], None),
    ],
)
def test_weighted_kappa(pairs: list[tuple[int, int]], expected: float | None) -> None:
    got = weighted_kappa(pairs)
    assert got == (None if expected is None else pytest.approx(expected))


def test_csv_round_trip_keeps_unsure_and_blank(tmp_path: Path) -> None:
    rows = [
        LabelRow("r#0", "a", 'Says "hi", then, a comma', 5, "4"),
        LabelRow("r#1", "b", "multi\nline", None, "u"),
        LabelRow("r#2", "c", "x", 3, ""),
    ]
    path = tmp_path / "labels.csv"
    write_labels(path, rows)
    assert read_labels(path) == rows


def test_collect_dedupes_and_skips_known() -> None:
    res = _results(("a", "same", 5), ("a", "same", 5), ("b", "other", 2), ("c", "no", None))
    existing = [LabelRow("old", "b", "other", 2, "3")]
    new = collect(res, "results.json@abc", existing)
    assert [(r.case, r.answer, r.judge_score) for r in new] == [("a", "same", 5)]


def test_agreement_prefers_the_current_judge_score() -> None:
    rows = [
        LabelRow("", "a", "x", 5, "5"),
        LabelRow("", "b", "y", 5, "2"),
        LabelRow("", "c", "z", 4, "u"),  # the person could not tell: left out
        LabelRow("", "d", "w", 4, ""),  # not labelled yet
    ]
    old = agreement(rows)
    assert old is not None and old.labelled == 2 and old.exact == 0.5 and old.within_one == 0.5
    # The judge was improved and now gives the bad answer a 2.
    now = agreement(rows, _results(("b", "y", 2)))
    assert now is not None and now.exact == 1.0 and now.kappa == pytest.approx(1.0)
    assert agreement([LabelRow("", "a", "x", 5, "")]) is None


def test_reports_state_agreement_or_ask_for_labels() -> None:
    base = _results(("a", "x", 5), ("b", "y", 4))
    cmp = compare(base, base, Config())
    nudge = render_comparison(cmp, base)
    assert "No human scores to check the LLM judge against yet" in nudge
    ag = agreement([LabelRow("", "a", "x", 5, "5"), LabelRow("", "b", "y", 4, "2")], base)
    text = render_comparison(cmp, base, agreement=ag)
    assert "Judge vs human scores on 2 labelled answers: exact 50.0%, within one point " in text
    assert "weighted κ" in text and "No human scores" not in text
    assert "Judge vs human scores on 2" in render_results(base, agreement=ag)
    no_judge = RunResults(
        meta=base.meta, runs=[CaseRun(**ZERO, case_id="a", repeat=0, passed=True, grades=[])]
    )
    assert "human scores" not in render_comparison(compare(no_judge, no_judge, Config()), no_judge)


def test_label_command_is_blind_saves_progress_and_reports(tmp_path: Path) -> None:
    results = tmp_path / "results.json"
    write_results(_results(("a", "first answer", 5), ("b", "second answer", 3)), results)
    labels = tmp_path / "labels.csv"
    cfg = tmp_path / "agentgate.yaml"
    cfg.write_text(f"suite: '{(tmp_path / 'none').as_posix()}'\n", encoding="utf-8")
    runner = CliRunner()
    args = ["label", "--results", str(results), "--labels", str(labels), "--config", str(cfg)]

    first = runner.invoke(app, args, input="9\n4\nq\n")
    assert first.exit_code == 0, first.output
    assert "2 new judged answer(s)" in first.output
    session = first.output.split("to label.")[1].split("Judge vs you")[0]
    assert "Answer:  first answer" in session and "Answer:  second answer" in session
    assert "judge" not in session.lower()  # blind: the judge's score is never shown
    assert [r.human_score for r in read_labels(labels)] == ["4", ""]

    second = runner.invoke(app, args, input="3\n")
    assert second.exit_code == 0, second.output
    assert "0 new judged answer(s)" in second.output and "1 to label" in second.output
    assert "Judge vs you on 2 answers: exact 50%" in second.output
    assert "judge_labels:" in second.output
