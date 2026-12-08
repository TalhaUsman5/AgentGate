"""scripts/calibrate_gate.py: the simulation harness behind docs/calibration/."""

from __future__ import annotations

import sys
from pathlib import Path

from agentgate.config import Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from calibrate_gate import Effect, Suite, apply_effect, run, simulate_once  # noqa: E402

FAST = Config(bootstrap_samples=200)


def test_effects_change_the_pass_probabilities_as_named() -> None:
    p = [1.0, 0.9, 0.5, 0.02]
    assert apply_effect(p, Effect("a", "none", 0)) == p
    assert apply_effect(p, Effect("b", "drop", 0.05)) == [0.95, 0.85, 0.45, 0.0]
    assert apply_effect(p, Effect("c", "break", 2)) == [0.0, 0.0, 0.5, 0.02]


def test_simulation_is_reproducible_from_its_seed() -> None:
    p = [0.7] * 6
    assert simulate_once(p, p, 3, 42, FAST) == simulate_once(p, p, 3, 42, FAST)


def test_deterministic_cases_never_raise_a_false_alarm() -> None:
    # Cases that always pass or always fail have no noise, so the CI is [0, 0].
    p = [1.0, 1.0, 0.0]
    for seed in range(20):
        fires, ci_alone, covers, width = simulate_once(p, p, 3, seed, FAST)
        assert (fires, ci_alone, covers, width) == (False, False, True, 0.0)


def test_a_total_collapse_is_always_caught() -> None:
    rows = run([Suite("s", (1.0,) * 8, 3)], [Effect("all break", "break", 8)], sims=5, n_boot=200)
    assert rows[0].true_change == -1.0 and rows[0].gate_fires == 1.0
