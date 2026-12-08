"""Monte Carlo check of the regression gate on pass rate.

Simulates suites of K cases x n repeats whose per-case pass probabilities are known, so the
true change is known. Each simulated baseline/current pair goes through the real gate
(`agentgate.compare.comparator.compare_metric`, default config: 5 pt threshold, 95% CI,
2000 bootstrap samples, seed 0), and we count:

- gate fires:   the gate reports a regression (threshold AND CI rule)
- CI alone:     the CI lies wholly below zero (what a CI-only rule would flag)
- CI covers:    the CI contains the true change (nominal: 95%)

With no true change ("A/A"), "gate fires" is the false-alarm rate. With a real drop, it is
the detection rate (power).

    uv run python scripts/calibrate_gate.py            # 500 sims per row, ~10 min on 16 cores
    uv run python scripts/calibrate_gate.py --sims 50  # quick look

Writes docs/calibration/simulation.json and docs/calibration/simulation.md.
"""

from __future__ import annotations

import argparse
import json
import random
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import fmean

from agentgate.compare.comparator import compare_metric
from agentgate.config import Config
from agentgate.metrics import CORE_METRICS
from agentgate.models import CaseRun

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "calibration"
PASS_RATE = next(m for m in CORE_METRICS if m.name == "pass_rate")

# Per-case pass rates observed in baseline/results.json (11 cases x 3 repeats).
DEMO_P = [1.0] * 9 + [2 / 3, 0.0]


@dataclass(frozen=True)
class Suite:
    name: str
    p: tuple[float, ...]
    repeats: int


@dataclass(frozen=True)
class Effect:
    name: str
    kind: str  # "none" | "break" (the k most reliable cases go to 0) | "drop" (every p - d)
    size: float


@dataclass
class Row:
    suite: str
    effect: str
    cases: int
    repeats: int
    true_change: float
    sims: int
    gate_fires: float
    ci_alone: float
    ci_covers: float
    mean_ci_width: float


def noisy_p(k: int, seed: int) -> tuple[float, ...]:
    rng = random.Random(seed)
    return tuple(round(rng.uniform(0.5, 1.0), 3) for _ in range(k))


def apply_effect(p: Sequence[float], effect: Effect) -> list[float]:
    if effect.kind == "none":
        return list(p)
    if effect.kind == "drop":
        return [max(0.0, x - effect.size) for x in p]
    if effect.kind == "break":
        order = sorted(range(len(p)), key=lambda i: -p[i])[: int(effect.size)]
        return [0.0 if i in order else x for i, x in enumerate(p)]
    raise ValueError(effect.kind)


def draw(p: Sequence[float], repeats: int, rng: random.Random) -> list[CaseRun]:
    return [
        CaseRun(
            case_id=f"c{i:02d}",
            repeat=r,
            passed=rng.random() < pk,
            grades=[],
            tokens_in=0,
            tokens_out=0,
            latency_s=0.0,
            steps=0,
            cost_usd=0.0,
        )
        for i, pk in enumerate(p)
        for r in range(repeats)
    ]


def simulate_once(
    base_p: Sequence[float], cur_p: Sequence[float], repeats: int, seed: int, cfg: Config
) -> tuple[bool, bool, bool, float]:
    """One baseline/current pair through the gate: (fires, ci_alone, covers, width)."""
    rng = random.Random(seed)
    base, cur = draw(base_p, repeats, rng), draw(cur_p, repeats, rng)
    m = compare_metric(PASS_RATE, cur, base, cfg)
    assert m is not None
    true = fmean(cur_p) - fmean(base_p)
    return m.regressed, m.ci_high < 0, m.ci_low <= true <= m.ci_high, m.ci_high - m.ci_low


def _job(
    args: tuple[Sequence[float], Sequence[float], int, int, int],
) -> tuple[bool, bool, bool, float]:
    base_p, cur_p, repeats, seed, n_boot = args
    return simulate_once(base_p, cur_p, repeats, seed, Config(bootstrap_samples=n_boot))


def run(
    suites: Sequence[Suite],
    effects: Sequence[Effect],
    sims: int,
    n_boot: int = 2000,
    mapper: Callable[..., object] = map,
) -> list[Row]:
    rows = []
    for si, suite in enumerate(suites):
        for ei, effect in enumerate(effects):
            cur_p = apply_effect(suite.p, effect)
            seeds = [1_000_000 * si + 10_000 * ei + i for i in range(sims)]
            jobs = [(suite.p, cur_p, suite.repeats, s, n_boot) for s in seeds]
            out = list(mapper(_job, jobs))  # type: ignore[call-overload]
            rows.append(
                Row(
                    suite=suite.name,
                    effect=effect.name,
                    cases=len(suite.p),
                    repeats=suite.repeats,
                    true_change=fmean(cur_p) - fmean(suite.p),
                    sims=sims,
                    gate_fires=fmean(o[0] for o in out),
                    ci_alone=fmean(o[1] for o in out),
                    ci_covers=fmean(o[2] for o in out),
                    mean_ci_width=fmean(o[3] for o in out),
                )
            )
    return rows


SUITES = [
    Suite("demo profile, 11 x 3", tuple(DEMO_P), 3),
    Suite("demo profile, 11 x 10", tuple(DEMO_P), 10),
    Suite("noisy, 11 x 3", noisy_p(11, seed=1), 3),
    Suite("noisy, 11 x 10", noisy_p(11, seed=1), 10),
    Suite("noisy, 40 x 3", noisy_p(40, seed=2), 3),
]
EFFECTS = [
    Effect("no change (A/A)", "none", 0),
    Effect("1 reliable case breaks", "break", 1),
    Effect("every case -5 pts", "drop", 0.05),
    Effect("every case -10 pts", "drop", 0.10),
    Effect("every case -20 pts", "drop", 0.20),
]


def pct(x: float) -> str:
    return f"{x:.0%}"


def render(rows: Sequence[Row], sims: int) -> str:
    se = (0.05 * 0.95 / sims) ** 0.5
    lines = [
        "# Gate calibration (simulation)",
        "",
        "Generated by `scripts/calibrate_gate.py`; data in `simulation.json`. Each row is "
        f"{sims} simulated baseline/current pairs run through the real gate on pass rate "
        "(5 pt threshold, 95% CI, 2000 bootstrap samples). Monte Carlo error is about "
        f"±{2 * se:.0%} near 5% and up to ±{2 * (0.25 / sims) ** 0.5:.0%} near 50%.",
        "",
        "- **Gate fires**: the gate reports a regression. With no change this is the "
        "false-alarm rate; otherwise it is the detection rate.",
        "- **CI alone**: the CI lies wholly below zero, i.e. what a CI-only rule would flag.",
        "- **CI covers**: the CI contains the true change (nominal 95%).",
        "",
        "| Suite | Change | True Δ | Gate fires | CI alone | CI covers | Mean CI width |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| {r.suite} | {r.effect} | {r.true_change * 100:+.1f} pts | {pct(r.gate_fires)} "
            f"| {pct(r.ci_alone)} | {pct(r.ci_covers)} | {r.mean_ci_width * 100:.1f} pts |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sims", type=int, default=500)
    ap.add_argument("--workers", type=int, default=None)
    args = ap.parse_args()
    with ProcessPoolExecutor(args.workers) as pool:
        rows = run(SUITES, EFFECTS, args.sims, mapper=lambda f, xs: pool.map(f, xs, chunksize=20))
    OUT.mkdir(parents=True, exist_ok=True)
    data = {
        "suites": [asdict(s) for s in SUITES],
        "effects": [asdict(e) for e in EFFECTS],
        "rows": [asdict(r) for r in rows],
    }
    (OUT / "simulation.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    (OUT / "simulation.md").write_text(render(rows, args.sims), encoding="utf-8", newline="\n")
    print(f"wrote {OUT / 'simulation.md'}")


if __name__ == "__main__":
    main()
