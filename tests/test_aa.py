"""A/A tests should hold the nominal 5% false-positive rate."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from liftlab.sequential import simulate_aa, ztest_pvalue


def _fixed_horizon_aa(n: int = 8000, n_sims: int = 400, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    y = rng.binomial(1, 0.04, size=n).astype(float)
    rejections = 0
    for _ in range(n_sims):
        t = rng.binomial(1, 0.5, n)
        y1, y0 = y[t == 1], y[t == 0]
        diff = y1.mean() - y0.mean()
        se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
        p = ztest_pvalue(diff, se**2)
        rejections += int(p < 0.05)
    return rejections / n_sims


def test_aa_fixed_horizon_near_5_percent():
    fpr = _fixed_horizon_aa()
    # 400 sims: binomial SE ≈ 1.1pp; allow a wide but still informative band.
    assert 0.02 <= fpr <= 0.09, f"FPR {fpr:.3f} is not near 5%"


def test_aa_peeking_inflates_and_msprt_controls():
    rng = np.random.default_rng(1)
    y = rng.binomial(1, 0.05, size=12_000).astype(float)
    out = simulate_aa(y, n_sims=150, n_looks=12, seed=1)
    assert out["fpr_peeking"] > out["fpr_always_valid"]
    assert out["fpr_always_valid"] <= 0.08
    assert out["fpr_peeking"] >= 0.08
