"""Delta-method SEs should match a bootstrap on Bernoulli outcomes."""

from __future__ import annotations

import numpy as np

from liftlab.ab import (
    bootstrap_binary_diff,
    bootstrap_ratio_diff,
    delta_method_ratio_se,
    se_diff_means,
)


def test_delta_matches_bootstrap_on_binary_means():
    p_t, p_c = 0.048, 0.041
    n_t, n_c = 80_000, 20_000
    se_d = se_diff_means(p_t, n_t, p_c, n_c)
    boot = bootstrap_binary_diff(p_t, n_t, p_c, n_c, n_boot=500, seed=0)
    ratio = se_d / boot["se"]
    assert 0.92 <= ratio <= 1.08, f"SE ratio {ratio:.3f}"


def test_delta_method_ratio_matches_bootstrap():
    rng = np.random.default_rng(2)
    n = 30_000
    visit = rng.binomial(1, 0.2, n)
    conv = visit * rng.binomial(1, 0.1, n)
    # two arms with a small rate difference
    t = rng.binomial(1, 0.5, n)
    def arm(mask):
        v = visit[mask]
        c = conv[mask]
        return {
            "n": int(mask.sum()),
            "visits": int(v.sum()),
            "conversions": int(c.sum()),
            "visit_rate": float(v.mean()),
            "conversion_rate": float(c.mean()),
            "var_visit": float(v.var(ddof=1)),
            "var_conv": float(c.var(ddof=1)),
            "cov_cv": float(np.cov(c, v)[0, 1]),
            "conv_per_visit": float(c.sum() / v.sum()),
        }

    a1, a0 = arm(t == 1), arm(t == 0)
    se_t = delta_method_ratio_se(
        a1["conversion_rate"], a1["visit_rate"], a1["var_conv"], a1["var_visit"], a1["cov_cv"], a1["n"]
    )
    se_c = delta_method_ratio_se(
        a0["conversion_rate"], a0["visit_rate"], a0["var_conv"], a0["var_visit"], a0["cov_cv"], a0["n"]
    )
    se_d = np.sqrt(se_t**2 + se_c**2)
    boot = bootstrap_ratio_diff(a1, a0, n_boot=300, seed=2)
    ratio = se_d / boot["se"]
    assert 0.85 <= ratio <= 1.15, f"ratio SE ratio {ratio:.3f}"
