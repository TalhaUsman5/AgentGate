"""Static checks on the composite action: valid YAML, and every agentgate flag exists."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from typer.testing import CliRunner

from agentgate.cli import app

ROOT = Path(__file__).resolve().parents[1]


def _load(path: Path) -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return data


def _agentgate_invocations(action: dict[str, Any]) -> list[tuple[str, list[str]]]:
    calls = []
    for step in action["runs"]["steps"]:
        script = step.get("run", "").replace("\\\n", " ")
        for m in re.finditer(r"agentgate (run|compare|report)([^\n]*)", script):
            calls.append((m.group(1), re.findall(r"(--[a-z-]+)", m.group(2))))
    return calls


def test_action_is_composite_with_expected_inputs() -> None:
    action = _load(ROOT / "action" / "action.yml")
    assert action["runs"]["using"] == "composite"
    for name in ("model", "config", "baseline", "fail-on-regression", "github-token"):
        assert name in action["inputs"]
    for step in action["runs"]["steps"]:
        if "run" in step:
            assert step.get("shell") == "bash", step.get("name")


def test_action_uses_only_real_cli_flags() -> None:
    calls = _agentgate_invocations(_load(ROOT / "action" / "action.yml"))
    assert {c for c, _ in calls} == {"run", "compare", "report"}
    runner = CliRunner()
    for command, flags in calls:
        output = runner.invoke(app, [command, "--help"], terminal_width=200).output
        # Rich forces ANSI styling when GITHUB_ACTIONS is set; strip it before matching.
        help_text = re.sub(r"\x1b\[[0-9;]*m", "", output)
        for flag in flags:
            assert flag in help_text, f"agentgate {command} has no {flag}"


def test_workflow_uses_local_action() -> None:
    wf = _load(ROOT / ".github" / "workflows" / "agentgate.yml")
    steps = wf["jobs"]["gate"]["steps"]
    assert any(s.get("uses") == "./action" for s in steps)
    assert wf["permissions"]["pull-requests"] == "write"
