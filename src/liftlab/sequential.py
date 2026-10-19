"""Peeking vs always-valid inference (mSPRT, Johari et al. 2017)."""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import norm

from liftlab.config import (
    ALPHA,
    N_AA_SEQ,
    N_SEQ_LOOKS,
    RESULTS_DIR,
    SEED,
    SEQ_SAMPLE_N,
)
from liftlab.data import connect
from liftlab.log import log


def msprt_pvalue(delta_hat: float, var_hat: float, tau2: float) -> float:
    """Always-valid p-value from a Gaussian mixture SPRT.

    H0: θ = 0 vs θ ~ N(0, τ²). Valid under optional stopping (Johari et al.).
    """
    v = float(var_hat)
    if v <= 0 or not np.isfinite(v):
        return 1.0
    lam = np.sqrt(v / (v + tau2)) * np.exp((delta_hat**2) * tau2 / (2.0 * v * (v + tau2)))
    if not np.isfinite(lam) or lam <= 0:
        return 1.0
    return float(min(1.0, 1.0 / lam))


def ztest_pvalue(delta_hat: float, var_hat: float) -> float:
    if var_hat <= 0:
        return 1.0
    z = abs(delta_hat) / np.sqrt(var_hat)
    return float(2 * (1 - norm.cdf(z)))


def _look_stats_from_prefix(
    n1: int, n0: int, s1: float, s0: float, ss1: float, ss0: float
) -> tuple[float, float, int, int]:
    if n0 < 30 or n1 < 30:
        return 0.0, 1.0, n0, n1
    m1, m0 = s1 / n1, s0 / n0
    v1 = (ss1 - s1 * s1 / n1) / (n1 - 1)
    v0 = (ss0 - s0 * s0 / n0) / (n0 - 1)
    var = max(v1, 0.0) / n1 + max(v0, 0.0) / n0
    return float(m1 - m0), float(var), n0, n1


def simulate_aa(
    y: np.ndarray,
    n_sims: int = N_AA_SEQ,
    n_looks: int = N_SEQ_LOOKS,
    alpha: float = ALPHA,
    seed: int = SEED,
    p_treat: float = 0.5,
) -> dict:
    """A/A simulations on real outcomes with random treatment labels.

    Daily peeking: reject if any look has a naive two-sided p < alpha.
    Always-valid: reject if any look has an mSPRT p < alpha.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    looks = np.linspace(max(n // n_looks, 2000), n, n_looks, dtype=int) - 1
    looks = np.unique(np.clip(looks, 0, n - 1))
    # Mixing variance: a small absolute effect on the visit-rate scale.
    tau2 = (0.005) ** 2
    peek_rej = 0
    valid_rej = 0
    peek_first = []
    valid_first = []
    y = np.asarray(y, dtype=np.float64)
    for _ in range(n_sims):
        t = rng.binomial(1, p_treat, n).astype(np.int8)
        order = rng.permutation(n)
        ys = y[order]
        ts = t[order]
        one = ts == 1
        zero = ~one
        cs_n1 = np.cumsum(one)
        cs_s1 = np.cumsum(ys * one)
        cs_ss1 = np.cumsum((ys * ys) * one)
        cs_s0 = np.cumsum(ys * zero)
        cs_ss0 = np.cumsum((ys * ys) * zero)
        peek_hit = False
        valid_hit = False
        for look_i, idx in enumerate(looks):
            i = int(idx)
            n1 = int(cs_n1[i])
            n0 = i + 1 - n1
            delta, var, n0, n1 = _look_stats_from_prefix(
                n1, n0, float(cs_s1[i]), float(cs_s0[i]), float(cs_ss1[i]), float(cs_ss0[i])
            )
            if n0 < 30 or n1 < 30:
                continue
            if not peek_hit and ztest_pvalue(delta, var) < alpha:
                peek_hit = True
                peek_first.append(look_i + 1)
            if not valid_hit and msprt_pvalue(delta, var, tau2) < alpha:
                valid_hit = True
                valid_first.append(look_i + 1)
            if peek_hit and valid_hit:
                break
        peek_rej += int(peek_hit)
        valid_rej += int(valid_hit)
    return {
        "n_sims": n_sims,
        "n_looks": int(len(looks)),
        "n_users": n,
        "alpha": alpha,
        "tau": 0.005,
        "fpr_peeking": peek_rej / n_sims,
        "fpr_always_valid": valid_rej / n_sims,
        "mean_look_peeking": float(np.mean(peek_first)) if peek_first else None,
        "mean_look_valid": float(np.mean(valid_first)) if valid_first else None,
        "rejections_peeking": peek_rej,
        "rejections_always_valid": valid_rej,
    }


def analyze() -> dict:
    con = connect(read_only=True)
    log(f"drawing {SEQ_SAMPLE_N:,} Criteo users for sequential A/A tests")
    df = con.execute(
        f"SELECT visit FROM criteo USING SAMPLE {SEQ_SAMPLE_N} ROWS (reservoir, {SEED})"
    ).fetchdf()
    con.close()
    y = df["visit"].to_numpy(dtype=np.float64)
    log(f"running {N_AA_SEQ} A/A simulations with {N_SEQ_LOOKS} looks")
    out = simulate_aa(y)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "sequential.json").write_text(json.dumps(out, indent=2))
    log(
        f"FPR peeking={100 * out['fpr_peeking']:.2f}% "
        f"always-valid={100 * out['fpr_always_valid']:.2f}% "
        f"(nominal {100 * ALPHA:.0f}%)"
    )
    return out
