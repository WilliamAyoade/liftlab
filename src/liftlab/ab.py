"""A/B analysis: difference in means, delta-method ratios, bootstrap CIs."""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import norm

from liftlab.config import ALPHA, N_BOOT, RESULTS_DIR, SEED
from liftlab.data import connect
from liftlab.log import log


def se_diff_means(p_t: float, n_t: int, p_c: float, n_c: int) -> float:
    """CLT SE for a difference of means. For binary outcomes this is Bernoulli variance."""
    return float(np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c))


def se_mean_unbounded(var_t: float, n_t: int, var_c: float, n_c: int) -> float:
    return float(np.sqrt(var_t / n_t + var_c / n_c))


def delta_method_ratio_se(mean_y: float, mean_v: float, var_y: float, var_v: float, cov_yv: float, n: int) -> float:
    """SE of R = E[Y]/E[V] via the delta method."""
    if mean_v == 0:
        return float("nan")
    grad_y = 1.0 / mean_v
    grad_v = -mean_y / (mean_v ** 2)
    var = (grad_y ** 2 * var_y + grad_v ** 2 * var_v + 2 * grad_y * grad_v * cov_yv) / n
    return float(np.sqrt(max(var, 0.0)))


def ci(estimate: float, se: float, alpha: float = ALPHA) -> tuple[float, float]:
    z = float(norm.ppf(1 - alpha / 2))
    return estimate - z * se, estimate + z * se


def bootstrap_binary_diff(
    p_t: float, n_t: int, p_c: float, n_c: int, n_boot: int = N_BOOT, seed: int = SEED
) -> dict:
    rng = np.random.default_rng(seed)
    diffs = rng.binomial(n_t, p_t, n_boot) / n_t - rng.binomial(n_c, p_c, n_boot) / n_c
    lo, hi = np.quantile(diffs, [ALPHA / 2, 1 - ALPHA / 2])
    return {"se": float(diffs.std(ddof=1)), "ci": [float(lo), float(hi)]}


def bootstrap_ratio_diff(arm_t: dict, arm_c: dict, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Nonparametric bootstrap of conversion-per-visit using multinomial user resampling."""
    rng = np.random.default_rng(seed)

    def cells(arm: dict) -> np.ndarray:
        n = arm["n"]
        visits = arm["visits"]
        conv = arm["conversions"]
        # (no visit), (visit no conv), (visit and conv)
        return np.array([n - visits, visits - conv, conv], dtype=float)

    def ratio_from_counts(c: np.ndarray) -> float:
        visits = c[1] + c[2]
        return float(c[2] / visits) if visits > 0 else 0.0

    ct, cc = cells(arm_t), cells(arm_c)
    pt, pc = ct / ct.sum(), cc / cc.sum()
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        st = rng.multinomial(int(ct.sum()), pt)
        sc = rng.multinomial(int(cc.sum()), pc)
        diffs[i] = ratio_from_counts(st) - ratio_from_counts(sc)
    lo, hi = np.quantile(diffs, [ALPHA / 2, 1 - ALPHA / 2])
    return {"se": float(diffs.std(ddof=1)), "ci": [float(lo), float(hi)]}


def _arm_moments(con, treatment: int) -> dict:
    row = con.execute(
        """
        SELECT
            COUNT(*) AS n,
            SUM(visit) AS visits,
            SUM(conversion) AS conversions,
            AVG(visit) AS visit_rate,
            AVG(conversion) AS conversion_rate,
            VAR_SAMP(visit) AS var_visit,
            VAR_SAMP(conversion) AS var_conv,
            COVAR_SAMP(conversion, visit) AS cov_cv,
            AVG(conversion)::DOUBLE / NULLIF(AVG(visit), 0) AS conv_per_visit
        FROM criteo
        WHERE treatment = ?
        """,
        [treatment],
    ).fetchone()
    return {
        "n": int(row[0]),
        "visits": int(row[1]),
        "conversions": int(row[2]),
        "visit_rate": float(row[3]),
        "conversion_rate": float(row[4]),
        "var_visit": float(row[5]),
        "var_conv": float(row[6]),
        "cov_cv": float(row[7]),
        "conv_per_visit": float(row[8]),
    }


def _effect_block(name: str, t: dict, c: dict, kind: str) -> dict:
    if kind == "visit":
        est_t, est_c = t["visit_rate"], c["visit_rate"]
        se_naive = se_diff_means(est_t, t["n"], est_c, c["n"])
        boot = bootstrap_binary_diff(est_t, t["n"], est_c, c["n"])
    elif kind == "conversion":
        est_t, est_c = t["conversion_rate"], c["conversion_rate"]
        se_naive = se_diff_means(est_t, t["n"], est_c, c["n"])
        boot = bootstrap_binary_diff(est_t, t["n"], est_c, c["n"])
    else:
        est_t, est_c = t["conv_per_visit"], c["conv_per_visit"]
        se_t = delta_method_ratio_se(
            t["conversion_rate"], t["visit_rate"], t["var_conv"], t["var_visit"], t["cov_cv"], t["n"]
        )
        se_c = delta_method_ratio_se(
            c["conversion_rate"], c["visit_rate"], c["var_conv"], c["var_visit"], c["cov_cv"], c["n"]
        )
        se_naive = float(np.sqrt(se_t**2 + se_c**2))
        boot = bootstrap_ratio_diff(t, c)

    abs_lift = est_t - est_c
    rel_lift = abs_lift / est_c if est_c else float("nan")
    # For binary means the "delta method" SE equals the usual CLT SE;
    # for the ratio metric it is the actual delta-method expression.
    se_delta = se_naive
    ci_naive = ci(abs_lift, se_naive)
    ci_delta = ci(abs_lift, se_delta)
    return {
        "metric": name,
        "control": est_c,
        "treated": est_t,
        "abs_lift": abs_lift,
        "abs_lift_pp": 100 * abs_lift,
        "rel_lift": rel_lift,
        "se_naive": se_naive,
        "se_delta": se_delta,
        "se_bootstrap": boot["se"],
        "delta_vs_bootstrap_se_ratio": se_delta / boot["se"] if boot["se"] else float("nan"),
        "ci_naive": list(ci_naive),
        "ci_delta": list(ci_delta),
        "ci_bootstrap": boot["ci"],
        "ci95": list(ci_delta),
    }


def analyze() -> dict:
    con = connect(read_only=True)
    log("A/B effects on full Criteo (naive / delta / bootstrap)")
    t = _arm_moments(con, 1)
    c = _arm_moments(con, 0)
    con.close()
    visit = _effect_block("visit", t, c, "visit")
    conv = _effect_block("conversion", t, c, "conversion")
    ratio = _effect_block("conv_per_visit", t, c, "ratio")
    se_ratio = float(
        np.mean(
            [
                visit["delta_vs_bootstrap_se_ratio"],
                conv["delta_vs_bootstrap_se_ratio"],
                ratio["delta_vs_bootstrap_se_ratio"],
            ]
        )
    )
    out = {
        "treated": t,
        "control": c,
        "visit": visit,
        "conversion": conv,
        "conv_per_visit": ratio,
        "delta_vs_bootstrap_se_ratio": se_ratio,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "ab.json").write_text(json.dumps(out, indent=2))
    log(
        f"visit lift {100 * visit['abs_lift']:.4f}pp "
        f"({100 * visit['rel_lift']:.2f}%) "
        f"[{100 * visit['ci95'][0]:.4f}, {100 * visit['ci95'][1]:.4f}]"
    )
    log(
        f"conversion lift {100 * conv['abs_lift']:.4f}pp "
        f"({100 * conv['rel_lift']:.2f}%)"
    )
    return out
