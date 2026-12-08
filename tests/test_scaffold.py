"""`agentgate init` and the generator it shares with the web app."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from typer.testing import CliRunner

from agentgate.cli import app
from agentgate.config import Threshold, default_thresholds, load_config
from agentgate.scaffold import (
    InitOptions,
    baseline_commands,
    config_yaml,
    init_files,
    workflow_yaml,
    yaml_scalar,
)
from agentgate.suite import load_injection_suite, load_suite
from tests.test_site import _node, needs_node

OPTIONS = [
    InitOptions(),
    InitOptions(mode="http", url="http://localhost:8000/run", inj="", comment=False),
    InitOptions(
        mode="http",
        url="https://agent.test/run?x=1",
        start="python -m app --port '8000'",
        model="llama3.2:3b",
        repeats=10,
        suite="tests/agent cases",
        inj="yes",
        fail=False,
    ),
]
THRESHOLDS: list[dict[str, Threshold]] = [
    default_thresholds(),
    {},
    {"pass_rate": Threshold(abs=0.1), "tokens": Threshold(abs=500, rel=0.333333333333)},
]


def test_yaml_scalars_stay_plain_only_when_unambiguous() -> None:
    assert yaml_scalar("suites/agent") == "suites/agent"
    assert yaml_scalar("ollama/qwen2.5:1.5b") == "ollama/qwen2.5:1.5b"
    for tricky in ("yes", "Off", "1.5", "-x", "a b", "a#b", "ü"):
        assert yaml.safe_load(f"k: {yaml_scalar(tricky)}")["k"] == tricky


@pytest.mark.parametrize("opts", OPTIONS)
def test_generated_config_and_workflow_load(opts: InitOptions, tmp_path: Path) -> None:
    th = {"pass_rate": Threshold(abs=0.1), "tokens": Threshold(rel=0.25)}
    (tmp_path / "agentgate.yaml").write_text(config_yaml(opts, th), encoding="utf-8")
    cfg = load_config(tmp_path / "agentgate.yaml")
    assert cfg.suite == (opts.suite or "suites/agent") and cfg.repeats == opts.repeats
    assert cfg.model == f"ollama/{opts.model}"
    assert cfg.http_url == (opts.url if opts.mode == "http" else None)
    assert cfg.adapter == (None if opts.mode == "http" else opts.adapter)
    assert cfg.injection_suite == (opts.inj or None)
    assert cfg.thresholds["pass_rate"] == th["pass_rate"]
    assert cfg.thresholds["tokens"] == th["tokens"]
    wf = yaml.safe_load(workflow_yaml(opts))
    step = wf["jobs"]["gate"]["steps"][1]
    assert step["uses"] == "TalhaUsman5/AgentGate/action@main"
    assert step["with"]["model"] == opts.model
    assert ("setup-command" in step["with"]) == (opts.mode == "http")
    assert step["with"].get("comment", "true") == str(opts.comment).lower()
    assert step["with"].get("fail-on-regression", "true") == str(opts.fail).lower()


def test_starter_suites_load(tmp_path: Path) -> None:
    files = init_files(InitOptions(inj="suites/injection"))
    for rel, content in files.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(content, encoding="utf-8")
    assert [c.id for c in load_suite(tmp_path / "suites/agent")] == ["small_talk_needs_no_tools"]
    assert len(load_injection_suite(tmp_path / "suites/injection")) == 1


def test_init_writes_files_and_never_overwrites_without_force(tmp_path: Path) -> None:
    runner = CliRunner()
    out = runner.invoke(app, ["init", "--directory", str(tmp_path)])
    assert out.exit_code == 0, out.output
    cfg = load_config(tmp_path / "agentgate.yaml")
    assert cfg.adapter == "my_agent.agentgate:build_adapter" and cfg.injection_suite is None
    assert (tmp_path / ".github/workflows/agentgate.yml").exists()
    assert "uv run agentgate run --out baseline/results.json" in out.output

    (tmp_path / "agentgate.yaml").write_text("mine\n", encoding="utf-8")
    args = ["init", "--directory", str(tmp_path), "--http-url", "http://localhost:3000/a"]
    again = runner.invoke(app, args)
    assert "skipped agentgate.yaml" in again.output
    assert (tmp_path / "agentgate.yaml").read_text(encoding="utf-8") == "mine\n"
    forced = runner.invoke(app, [*args, "--force"])
    assert forced.exit_code == 0
    assert load_config(tmp_path / "agentgate.yaml").http_url == "http://localhost:3000/a"


@pytest.mark.parametrize("args", [["--http-url", "localhost:3000"], ["--adapter", "not a module"]])
def test_init_rejects_bad_targets(args: list[str], tmp_path: Path) -> None:
    out = CliRunner().invoke(app, ["init", "--directory", str(tmp_path), *args])
    assert out.exit_code != 0 and not (tmp_path / "agentgate.yaml").exists()


@needs_node
def test_init_matches_the_web_app() -> None:
    items = [(o, t) for o in OPTIONS for t in THRESHOLDS]
    job = [[o.model_dump(), {k: v.model_dump() for k, v in t.items()}] for o, t in items]
    js = _node({"kind": "ci", "items": job})
    for (o, t), files in zip(items, js, strict=True):
        assert files["config"] == config_yaml(o, t)
        assert files["workflow"] == workflow_yaml(o)
        assert files["baseline"] == baseline_commands(o)
