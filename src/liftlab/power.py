"""Power / minimum-detectable-effect calculator, validated on real outcomes."""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import norm

from liftlab.config import ALPHA, POWER_SIMS, RESULTS_DIR, SEED
from liftlab.data import connect
from liftlab.log import log


def mde_binary(
    n_per_arm: int,
    p_control: float,
    alpha: float = ALPHA,
    power: float = 0.8,
    relative: bool = False,
) -> dict:
    """Two-sample MDE for a binary metric. Iterates because treated variance depends on p_t."""
    z_a = float(norm.ppf(1 - alpha / 2))
    z_b = float(norm.ppf(power))
    # start with equal-variance approximation
    se = np.sqrt(2 * p_control * (1 - p_control) / n_per_arm)
    delta = (z_a + z_b) * se
    for _ in range(20):
        p_t = min(max(p_control + delta, 1e-9), 1 - 1e-9)
        se = np.sqrt(p_t * (1 - p_t) / n_per_arm + p_control * (1 - p_control) / n_per_arm)
        delta = (z_a + z_b) * se
    return {
        "n_per_arm": n_per_arm,
        "p_control": p_control,
        "alpha": alpha,
        "power": power,
        "mde_abs": float(delta),
        "mde_pp": 100 * float(delta),
        "mde_rel": float(delta / p_control) if p_control else float("nan"),
    }


def power_at_effect(n_per_arm: int, p_control: float, delta: float, alpha: float = ALPHA) -> float:
    p_t = min(max(p_control + delta, 1e-9), 1 - 1e-9)
    se = np.sqrt(p_t * (1 - p_t) / n_per_arm + p_control * (1 - p_control) / n_per_arm)
    z_a = float(norm.ppf(1 - alpha / 2))
    z = delta / se
    return float(1 - norm.cdf(z_a - z) + norm.cdf(-z_a - z))


def simulate_power(
    y_control: np.ndarray,
    n_per_arm: int,
    delta: float,
    n_sims: int = POWER_SIMS,
    alpha: float = ALPHA,
    seed: int = SEED,
) -> dict:
    """Inject a known lift into resampled real control outcomes and measure rejection rate."""
    rng = np.random.default_rng(seed)
    p0 = float(y_control.mean())
    p1 = min(max(p0 + delta, 0.0), 1.0)
    rejections = 0
    estimates = []
    for _ in range(n_sims):
        c = rng.choice(y_control, size=n_per_arm, replace=True)
        # treated: resample control outcomes then flip a share of zeros to ones
        t = rng.choice(y_control, size=n_per_arm, replace=True).astype(float)
        # shift mean from p0 to p1 by randomly setting additional conversions
        need = p1 - t.mean()
        if need > 0:
            zeros = np.where(t == 0)[0]
            n_flip = int(round(need * n_per_arm))
            n_flip = min(n_flip, len(zeros))
            if n_flip:
                t[rng.choice(zeros, size=n_flip, replace=False)] = 1.0
        elif need < 0:
            ones = np.where(t == 1)[0]
            n_flip = int(round(-need * n_per_arm))
            n_flip = min(n_flip, len(ones))
            if n_flip:
                t[rng.choice(ones, size=n_flip, replace=False)] = 0.0
        diff = t.mean() - c.mean()
        se = np.sqrt(t.var(ddof=1) / n_per_arm + c.var(ddof=1) / n_per_arm)
        z = abs(diff) / se if se > 0 else 0.0
        p = 2 * (1 - norm.cdf(z))
        rejections += int(p < alpha)
        estimates.append(float(diff))
    return {
        "empirical_power": rejections / n_sims,
        "mean_estimate": float(np.mean(estimates)),
        "n_sims": n_sims,
        "n_per_arm": n_per_arm,
        "injected_delta": delta,
        "p_control": p0,
    }


def analyze() -> dict:
    con = connect(read_only=True)
    log("power / MDE calculator validated on Criteo control visits")
    y = con.execute(
        f"""
        SELECT visit FROM (
            SELECT visit, treatment FROM criteo USING SAMPLE 400000 ROWS (reservoir, {SEED})
        ) s
        WHERE treatment = 0
        """
    ).fetchdf()["visit"].to_numpy(dtype=float)
    n_full = int(con.execute("SELECT COUNT(*) FROM criteo WHERE treatment = 0").fetchone()[0])
    n_t = int(con.execute("SELECT COUNT(*) FROM criteo WHERE treatment = 1").fetchone()[0])
    con.close()
    p0 = float(y.mean())
    # MDE if we used a 50k-per-arm study, and MDE of the actual Criteo split
    plan_n = 50_000
    planned = mde_binary(plan_n, p0)
    actual = mde_binary(min(n_full, n_t), p0)
    log(f"simulating power at planned MDE (n={plan_n:,} per arm, {POWER_SIMS} sims)")
    sim = simulate_power(y, plan_n, planned["mde_abs"])
    analytic = power_at_effect(plan_n, p0, planned["mde_abs"])
    out = {
        "p_control_visit": p0,
        "planned_50k": planned,
        "actual_experiment_mde": actual,
        "simulation": sim,
        "analytic_power_at_mde": analytic,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "power.json").write_text(json.dumps(out, indent=2))
    log(
        f"MDE at 50k/arm = {planned['mde_pp']:.3f}pp; "
        f"simulated power {100 * sim['empirical_power']:.1f}% "
        f"(analytic {100 * analytic:.1f}%)"
    )
    return out
