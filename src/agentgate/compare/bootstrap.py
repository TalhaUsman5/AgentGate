"""Bootstrap confidence interval for the difference of two means.

Resampling is stratified by case: within each case, runs are resampled with replacement,
so every bootstrap replicate keeps the suite's case mix. This matters because cases differ
in difficulty far more than repeats of one case differ from each other.
"""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Sequence

Sample = tuple[str, float]
"""(case_id, value)"""


def _strata(samples: Sequence[Sample]) -> list[list[float]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for case_id, value in samples:
        groups[case_id].append(value)
    return [groups[k] for k in sorted(groups)]


def _resampled_mean(strata: list[list[float]], rng: random.Random) -> float:
    total, n = 0.0, 0
    for values in strata:
        k = len(values)
        total += sum(values[rng.randrange(k)] for _ in range(k))
        n += k
    return total / n


def mean(samples: Sequence[Sample]) -> float:
    return sum(v for _, v in samples) / len(samples)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated percentile, q in [0, 1]."""
    if not sorted_values:
        raise ValueError("no values")
    pos = q * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def diff_ci(
    current: Sequence[Sample],
    baseline: Sequence[Sample],
    *,
    n_boot: int = 2000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap CI of mean(current) - mean(baseline)."""
    if not current or not baseline:
        raise ValueError("both sides need samples")
    rng = random.Random(seed)
    cur, base = _strata(current), _strata(baseline)
    diffs = sorted(_resampled_mean(cur, rng) - _resampled_mean(base, rng) for _ in range(n_boot))
    alpha = (1 - confidence) / 2
    return percentile(diffs, alpha), percentile(diffs, 1 - alpha)
