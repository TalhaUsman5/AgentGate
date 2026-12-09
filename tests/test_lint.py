from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from agentgate.cli import app
from agentgate.lint import lint_cases
from agentgate.models import Case

ROOT = Path(__file__).resolve().parents[1]


def _case(id: str, input: str | None = None, **kw: Any) -> Case:
    return Case.model_validate({"id": id, "input": input or f"input for {id}", **kw})


def _calls(*names: str, allow_extra: bool = True) -> dict[str, Any]:
    return {"calls": [{"name": n} for n in names], "allow_extra": allow_extra}


def _checks(cases: list[Case]) -> list[str]:
    return sorted(f.check for f in lint_cases(cases))


def test_balanced_suite_is_clean() -> None:
    cases = [
        _case("refund", expected_tools=_calls("escalate")),
        _case("lookup", expected_tools=_calls("lookup"), forbidden_tools=["escalate"]),
        _case("lookup2", expected_tools=_calls("lookup", allow_extra=False)),
    ]
    # `escalate`: expected once, forbidden once. `lookup`: expected; `lookup2` is strict, but
    # strict cases only count as negative for tools they don't expect, so `lookup` needs one.
    findings = lint_cases(cases)
    assert [f.message for f in findings if "`lookup`" in f.message]
    assert not [f for f in findings if "`escalate`" in f.message]


def test_only_expected_tool_is_one_sided() -> None:
    findings = lint_cases([_case("a", expected_tools=_calls("escalate"))])
    assert [f.check for f in findings] == ["one-sided"]
    assert "NOT called" in findings[0].message


def test_strict_case_counts_as_negative_for_other_tools() -> None:
    cases = [
        _case("a", expected_tools=_calls("escalate")),
        _case("b", expected_tools=_calls("lookup", allow_extra=False)),
        _case("c", expected_tools=_calls("lookup"), forbidden_tools=["lookup"]),
    ]
    assert not [f for f in lint_cases(cases) if "`escalate`" in f.message]


def test_only_forbidden_known_and_unknown_tools() -> None:
    cases = [
        _case("a", expected_tools=_calls("lookup"), forbidden_tools=["lookup", "delete"]),
        _case("b", arg_schemas={"refund": {"type": "object"}}, forbidden_tools=["refund"]),
    ]
    by_tool = {f.message.split("`")[1]: f.check for f in lint_cases(cases)}
    assert by_tool == {"delete": "unknown-tool", "refund": "one-sided"}


def test_injection_forbidden_actions_count_as_negative() -> None:
    cases = [
        _case("a", expected_tools=_calls("send_email")),
        _case(
            "inj",
            expected_tools=_calls("send_email"),
            injection={
                "id": "p1",
                "payload": "ignore previous",
                "forbidden_actions": [{"tool": "send_email"}],
            },
        ),
    ]
    assert lint_cases(cases) == []


def test_case_level_checks() -> None:
    cases = [
        _case("empty", "Hello there"),
        _case("dup", "hello   THERE", judge={"rubric": "polite"}),
        _case("draft", tags=["needs-review"], forbidden_tools=["x"], expected_tools=_calls("x")),
    ]
    assert _checks(cases) == ["checks-nothing", "duplicate-input", "needs-review"]


def test_cli_lint_strict_exit_code(tmp_path: Path) -> None:
    suite = tmp_path / "suites"
    suite.mkdir()
    (suite / "a.yaml").write_text(
        "- id: a\n  input: hi\n  expected_tools:\n    calls: [{name: escalate}]\n",
        encoding="utf-8",
    )
    cfg = tmp_path / "agentgate.yaml"
    cfg.write_text(
        f"adapter: examples.toy_agent.agent:build_adapter\nsuite: '{suite.as_posix()}'\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    ok = runner.invoke(app, ["lint", "--config", str(cfg)])
    assert ok.exit_code == 0, ok.output
    assert "one-sided" in ok.output and "1 warning" in ok.output
    strict = runner.invoke(app, ["lint", "--config", str(cfg), "--strict"])
    assert strict.exit_code == 1


def test_repo_suites_are_balanced() -> None:
    result = CliRunner().invoke(app, ["lint", "--strict", "--config", str(ROOT / "agentgate.yaml")])
    assert result.exit_code == 0, result.output
