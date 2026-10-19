"""CUPED estimates stay unbiased and reduce variance in simulation."""

from __future__ import annotations

import numpy as np

from liftlab.cuped import cuped_ate


def test_cuped_unbiased_and_lower_variance():
    rng = np.random.default_rng(7)
    tau = 0.4
    n_sims = 80
    n = 8_000
    cuped_est = []
    naive_est = []
    cuped_var = []
    naive_var = []
    for _ in range(n_sims):
        x = rng.normal(size=(n, 3))
        w = rng.binomial(1, 0.5, n)
        y = 1.2 + tau * w + x @ np.array([1.0, -0.7, 0.5]) + rng.normal(scale=1.0, size=n)
        out = cuped_ate(y, w, x)
        cuped_est.append(out["ate_cuped"])
        naive_est.append(out["ate_naive"])
        cuped_var.append(out["var_cuped"])
        naive_var.append(out["var_naive"])
    assert abs(np.mean(cuped_est) - tau) < 0.03
    assert abs(np.mean(naive_est) - tau) < 0.05
    assert np.mean(cuped_var) < 0.7 * np.mean(naive_var)


def test_cuped_beats_naive_mse():
    rng = np.random.default_rng(11)
    tau = -0.25
    n = 6_000
    x = rng.normal(size=(n, 2))
    w = rng.binomial(1, 0.5, n)
    y = tau * w + 2.0 * x[:, 0] + rng.normal(size=n)
    out = cuped_ate(y, w, x)
    assert (out["ate_cuped"] - tau) ** 2 < (out["ate_naive"] - tau) ** 2 + 0.01
    assert out["var_cuped"] < out["var_naive"]
