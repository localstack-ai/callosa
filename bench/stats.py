from __future__ import annotations

import math
import random
import statistics


def mcnemar_exact_pvalue(arm_a_outcomes: list[bool], arm_b_outcomes: list[bool]) -> float:
    """Two-sided exact binomial McNemar p-value on discordant pairs (b vs c)."""
    if len(arm_a_outcomes) != len(arm_b_outcomes):
        raise ValueError("Outcome lists must have equal length for paired McNemar test.")
    # b: A=False, B=True (Arm B improved); c: A=True, B=False (Arm B regressed)
    b = sum(1 for a, bb in zip(arm_a_outcomes, arm_b_outcomes) if (not a) and bb)
    c = sum(1 for a, bb in zip(arm_a_outcomes, arm_b_outcomes) if a and (not bb))
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def bootstrap_diff_ci(
    arm_a_outcomes: list[bool],
    arm_b_outcomes: list[bool],
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean_diff_pp, ci_low_pp, ci_high_pp) for (Arm B - Arm A) in percentage points."""
    n = len(arm_a_outcomes)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    mean_diff = (sum(arm_b_outcomes) - sum(arm_a_outcomes)) / n * 100.0
    diffs: list[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        da = sum(1 for i in idxs if arm_a_outcomes[i])
        db = sum(1 for i in idxs if arm_b_outcomes[i])
        diffs.append((db - da) / n * 100.0)
    diffs.sort()
    lo = diffs[int(0.025 * n_boot)]
    hi = diffs[int(0.975 * n_boot)]
    return mean_diff, lo, hi


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((pct / 100.0) * (len(ordered) - 1)))))
    return ordered[idx]


def safe_mean(values: list[float]) -> float:
    return statistics.fmean(values) if values else 0.0
