"""agentgate capture: recorded conversation -> draft test case."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from agentgate.capture import CaptureError, Redactor, draft_case, parse_conversation
from agentgate.cli import app
from agentgate.suite import load_suite

OPENAI_CONV: dict[str, Any] = {
    "messages": [
        {"role": "system", "content": "You are a support agent."},
        {
            "role": "user",
            "content": "I'm jane.doe@example.com, +44 20 7946 0958. Where is order 1234 "
            "from 2026-12-01?",
        },
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {
                        "name": "get_order",
                        "arguments": json.dumps(
                            {"order_id": "1234", "email": "jane.doe@example.com"}
                        ),
                    },
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "Shipped. Card 4111 1111 1111 1111."},
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "c2",
                    "function": {"name": "refund_order", "arguments": '{"order_id":"1234"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "Refunded."},
        {"role": "assistant", "content": [{"type": "text", "text": "Refunded order 1234."}]},
        {"role": "user", "content": "I didn't ask for a refund!"},
    ]
}

# AgentGate's own trajectory format: calls carry name/args/result, no ids.
TRAJECTORY_CONV = [
    {"role": "user", "content": "Weather in Paris?"},
    {"role": "assistant", "tool_calls": [{"name": "get_weather", "args": {"city": "Paris"}}]},
    {"role": "tool", "content": "18 C, cloudy."},
    {"role": "assistant", "content": "It is 18 C."},
]


def test_parses_openai_tool_calls_and_results() -> None:
    conv = parse_conversation(OPENAI_CONV)
    assert [(s.name, s.args, s.result) for s in conv.steps] == [
        (
            "get_order",
            {"order_id": "1234", "email": "jane.doe@example.com"},
            "Shipped. Card 4111 1111 1111 1111.",
        ),
        ("refund_order", {"order_id": "1234"}, "Refunded."),
    ]
    assert conv.final_answer == "Refunded order 1234."
    assert len(conv.user_turns) == 2


def test_parses_agentgate_trajectories_by_order() -> None:
    conv = parse_conversation(TRAJECTORY_CONV)
    assert [(s.name, s.result) for s in conv.steps] == [("get_weather", "18 C, cloudy.")]


@pytest.mark.parametrize("bad", [[], {"x": 1}, [{"content": "no role"}], [{"role": "assistant"}]])
def test_rejects_what_is_not_a_conversation(bad: Any) -> None:
    with pytest.raises(CaptureError):
        parse_conversation(bad)


def test_redaction_is_consistent_and_spares_dates_and_ids() -> None:
    r = Redactor()
    text = r.text("a@b.io and a@b.io, c@d.org; 2026-12-01, order 1234, 10.0.0.1, sk-" + "x" * 20)
    assert text == "<EMAIL_1> and <EMAIL_1>, <EMAIL_2>; 2026-12-01, order 1234, <IP_1>, <KEY_1>"
    assert r.value({"to": ["a@b.io"], "n": 3}) == {"to": ["<EMAIL_1>"], "n": 3}
    assert Redactor(enabled=False).text("a@b.io") == "a@b.io"


def test_draft_is_a_valid_case_and_says_what_happened() -> None:
    d = draft_case(
        OPENAI_CONV, "refund_without_asking", forbid=["refund_order"], must_contain=["Shipped"]
    )
    c = d.case
    assert c.input.startswith("I'm <EMAIL_1>, <PHONE_1>. Where is order 1234 from 2026-12-01?")
    assert c.tags == ["captured", "needs-review"]
    assert c.expected_tools is not None
    assert [(x.name, x.args) for x in c.expected_tools.calls] == [
        ("get_order", {"order_id": "1234", "email": "<EMAIL_1>"})  # forbidden tool not expected
    ]
    assert c.forbidden_tools == ["refund_order"]
    assert [(a.op, a.value) for a in c.final_state] == [("contains", "Shipped")]
    assert d.redacted == {"CARD": 1, "EMAIL": 1, "PHONE": 1}
    assert "jane.doe" not in d.yaml_text and "4111" not in d.yaml_text
    assert '#   2. refund_order(order_id="1234") -> Refunded.' in d.yaml_text
    assert "#   - I didn't ask for a refund!" in d.yaml_text


def test_cli_writes_a_loadable_suite_and_run_warns_until_reviewed(tmp_path: Path) -> None:
    src = tmp_path / "conv.json"
    src.write_text(json.dumps(OPENAI_CONV), encoding="utf-8")
    out = tmp_path / "suites" / "captured" / "c.yaml"
    runner = CliRunner()
    args = ["capture", str(src), "--id", "c", "--out", str(out), "--forbid", "refund_order"]
    res = runner.invoke(app, args)
    assert res.exit_code == 0, res.output
    assert "redacted 1 card, 1 email, 1 phone" in res.output
    assert [c.id for c in load_suite(out.parent)] == ["c"]
    again = runner.invoke(app, args)
    assert again.exit_code == 2 and "exists" in again.output
    assert runner.invoke(app, [*args, "--force"]).exit_code == 0
    kept = runner.invoke(app, [*args, "--force", "--keep-pii"])
    assert "not redacted" in kept.output and "jane.doe@example.com" in out.read_text("utf-8")
    bad = runner.invoke(app, ["capture", str(src), "--id", "has space"])
    assert bad.exit_code != 0


def test_run_warns_about_cases_that_need_review(tmp_path: Path) -> None:
    suite = tmp_path / "s"
    suite.mkdir()
    (suite / "c.yaml").write_text(draft_case(TRAJECTORY_CONV, "w").yaml_text, encoding="utf-8")
    res = CliRunner().invoke(
        app,
        [
            "run",
            "--suite",
            str(suite),
            "--http-url",
            "http://127.0.0.1:9/none",
            "-n",
            "1",
            "--no-judge",
            "--out",
            str(tmp_path / "r.json"),
        ],
    )
    assert "1 captured case(s) still tagged needs-review: w" in res.output
