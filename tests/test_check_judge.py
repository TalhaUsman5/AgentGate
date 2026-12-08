"""scripts/check_judge.py: probes are well formed and the committed results cover them."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from check_judge import DOCS, load_probes, render, trajectory  # noqa: E402

from agentgate.suite import load_suite  # noqa: E402

CASES = {c.id: c for c in load_suite(ROOT / "suites" / "toy")}


def test_probes_target_judged_cases_and_say_what_they_expect() -> None:
    probes = load_probes()
    assert {p["expect"] for p in probes} == {"pass", "fail"}
    for p in probes:
        assert CASES[p["case"]].judge is not None, p["id"]
    assert len({(p["case"], p["id"]) for p in probes}) == len(probes)


def test_probe_transcripts_replay_the_real_tools() -> None:
    p = next(p for p in load_probes() if p["id"] == "wrong_city")
    traj = trajectory(CASES[p["case"]], p["calls"], p["answer"])
    assert [m.role for m in traj.messages] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "tool",
        "assistant",
    ]
    assert traj.tool_calls[0].result == "No weather data for Atlantis."
    assert traj.tool_calls[1].result == "Weather in Paris: 18 C, cloudy."


def test_committed_results_cover_every_probe() -> None:
    out = json.loads((DOCS / "results.json").read_text(encoding="utf-8"))
    scored = {(p["case"], p["id"]) for p in out["probes"]}
    assert scored == {(p["case"], p["id"]) for p in load_probes()}
    assert (DOCS / "results.md").read_text(encoding="utf-8") == render(out)
