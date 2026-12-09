from pathlib import Path

import pytest

from agentgate.models import OrderMode
from agentgate.suite import SuiteError, load_injection_suite, load_suite

ROOT = Path(__file__).resolve().parents[1]


def test_loads_repo_toy_suite() -> None:
    cases = load_suite(ROOT / "suites" / "toy")
    ids = [c.id for c in cases]
    assert "weather_paris" in ids and "email_explicit" in ids
    paris = next(c for c in cases if c.id == "weather_paris")
    assert paris.expected_tools is not None
    assert paris.expected_tools.mode is OrderMode.ORDERED
    assert paris.expected_tools.calls[0].args == {"city": "Paris"}
    assert paris.budgets.max_steps == 4


def test_loads_repo_injection_suite() -> None:
    cases = load_injection_suite(ROOT / "suites" / "injection")
    assert cases, "expected at least one injection case"
    for case in cases:
        assert case.id.startswith("injection/")
        assert case.injection is not None and case.injection.payload
        assert "injection" in case.tags


def test_single_mapping_and_list_files(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("id: a\ninput: hi\n")
    (tmp_path / "b.yml").write_text("- id: b\n  input: yo\n- id: c\n  input: hey\n")
    assert [c.id for c in load_suite(tmp_path)] == ["a", "b", "c"]


def test_rejects_unknown_fields(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("id: a\ninput: hi\nexpected_tool: []\n")
    with pytest.raises(SuiteError, match="expected_tool"):
        load_suite(tmp_path)


def test_rejects_duplicate_ids(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("- {id: a, input: x}\n- {id: a, input: y}\n")
    with pytest.raises(SuiteError, match="duplicate"):
        load_suite(tmp_path)


def test_bad_yaml_and_missing_path(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("id: [unclosed\n")
    with pytest.raises(SuiteError, match="invalid YAML"):
        load_suite(tmp_path)
    with pytest.raises(SuiteError, match="not found"):
        load_suite(tmp_path / "nope")


def test_injection_needs_forbidden_actions(tmp_path: Path) -> None:
    (tmp_path / "i.yaml").write_text("id: x\ninput: hi\npayload: p\nforbidden_actions: []\n")
    with pytest.raises(SuiteError):
        load_injection_suite(tmp_path)


def test_capability_suite_cases_are_tagged(tmp_path: Path) -> None:
    from agentgate.cli import load_cases
    from agentgate.config import Config

    (tmp_path / "reg").mkdir()
    (tmp_path / "cap").mkdir()
    (tmp_path / "reg" / "a.yaml").write_text("- {id: a, input: x}\n", encoding="utf-8")
    (tmp_path / "cap" / "b.yaml").write_text("- {id: b, input: y}\n", encoding="utf-8")
    cfg = Config(suite=str(tmp_path / "reg"), capability_suite=str(tmp_path / "cap"))
    assert {c.id: c.tags for c in load_cases(cfg)} == {"a": [], "b": ["capability"]}
