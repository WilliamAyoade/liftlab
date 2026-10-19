"""DuckDB SQL layer: experiment metrics, SRM, covariate balance."""

from __future__ import annotations

import json

import numpy as np
from scipy.stats import chi2

from liftlab.config import (
    CRITEO_FEATURES,
    CRITEO_P_TREAT,
    HILLSTROM_P_ARM,
    RESULTS_DIR,
    SQL_DIR,
)
from liftlab.data import connect
from liftlab.log import log


def _read_sql(name: str) -> str:
    return (SQL_DIR / name).read_text()


def srm_chi_square(counts: list[int], probs: list[float]) -> dict:
    n = float(sum(counts))
    expected = np.array(probs, dtype=float) * n
    observed = np.array(counts, dtype=float)
    stat = float(np.sum((observed - expected) ** 2 / expected))
    df = len(counts) - 1
    p = float(chi2.sf(stat, df))
    return {
        "observed": [int(c) for c in counts],
        "expected": expected.tolist(),
        "chi2": stat,
        "df": df,
        "p_value": p,
    }


def standardized_mean_diff(mean_t: float, mean_c: float, var_t: float, var_c: float) -> float:
    denom = np.sqrt(0.5 * (var_t + var_c))
    if denom == 0 or not np.isfinite(denom):
        return 0.0
    return float((mean_t - mean_c) / denom)


def criteo_metrics(con) -> dict:
    metrics = con.execute(_read_sql("metrics.sql")).fetchdf()
    srm_row = con.execute(_read_sql("srm.sql")).fetchone()
    n_treated, n_control, n = int(srm_row[0]), int(srm_row[1]), int(srm_row[2])
    srm = srm_chi_square([n_control, n_treated], [1 - CRITEO_P_TREAT, CRITEO_P_TREAT])

    parts = []
    for feat in CRITEO_FEATURES:
        parts.extend(
            [
                f"AVG(CASE WHEN treatment = 1 THEN {feat} END) AS {feat}_mean_t",
                f"AVG(CASE WHEN treatment = 0 THEN {feat} END) AS {feat}_mean_c",
                f"VAR_SAMP(CASE WHEN treatment = 1 THEN {feat} END) AS {feat}_var_t",
                f"VAR_SAMP(CASE WHEN treatment = 0 THEN {feat} END) AS {feat}_var_c",
            ]
        )
    bal_row = con.execute(f"SELECT {', '.join(parts)} FROM criteo").fetchdf().iloc[0]
    balance = []
    for feat in CRITEO_FEATURES:
        smd = standardized_mean_diff(
            float(bal_row[f"{feat}_mean_t"]),
            float(bal_row[f"{feat}_mean_c"]),
            float(bal_row[f"{feat}_var_t"]),
            float(bal_row[f"{feat}_var_c"]),
        )
        balance.append(
            {
                "feature": feat,
                "mean_t": float(bal_row[f"{feat}_mean_t"]),
                "mean_c": float(bal_row[f"{feat}_mean_c"]),
                "smd": smd,
            }
        )
    max_smd = max(abs(b["smd"]) for b in balance)

    by_arm = {}
    for _, r in metrics.iterrows():
        by_arm[int(r["treatment"])] = {
            "n": int(r["n"]),
            "visits": int(r["visits"]),
            "conversions": int(r["conversions"]),
            "visit_rate": float(r["visit_rate"]),
            "conversion_rate": float(r["conversion_rate"]),
            "conv_per_visit": float(r["conv_per_visit"]),
        }
    treated_share = n_treated / n
    return {
        "users": n,
        "n_treated": n_treated,
        "n_control": n_control,
        "treated_share": treated_share,
        "conversion_control": by_arm[0]["conversion_rate"],
        "conversion_treated": by_arm[1]["conversion_rate"],
        "visit_control": by_arm[0]["visit_rate"],
        "visit_treated": by_arm[1]["visit_rate"],
        "srm": srm,
        "srm_p": srm["p_value"],
        "balance": balance,
        "max_abs_smd": max_smd,
        "arms": by_arm,
        "intended_p_treat": CRITEO_P_TREAT,
    }


def hillstrom_metrics(con) -> dict:
    metrics = con.execute(_read_sql("hillstrom_metrics.sql")).fetchdf()
    srm_df = con.execute(_read_sql("hillstrom_srm.sql")).fetchdf()
    counts = [int(x) for x in srm_df["n"].tolist()]
    srm = srm_chi_square(counts, [HILLSTROM_P_ARM] * len(counts))
    arms = {}
    for _, r in metrics.iterrows():
        arms[str(r["segment"])] = {
            "n": int(r["n"]),
            "visit_rate": float(r["visit_rate"]),
            "conversion_rate": float(r["conversion_rate"]),
            "spend": float(r["spend"]),
        }
    n = int(sum(counts))
    return {
        "users": n,
        "arms": arms,
        "srm": srm,
        "srm_p": srm["p_value"],
        "segments": srm_df.to_dict(orient="records"),
    }


def run() -> dict:
    con = connect(read_only=True)
    log("SQL metrics + SRM + balance on Criteo")
    criteo = criteo_metrics(con)
    log("SQL metrics + SRM on Hillstrom")
    hill = hillstrom_metrics(con)
    con.close()
    out = {"criteo": criteo, "hillstrom": hill}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "sql_layer.json"
    path.write_text(json.dumps(out, indent=2))
    log(
        f"Criteo n={criteo['users']:,} treated={100 * criteo['treated_share']:.2f}% "
        f"SRM p={criteo['srm_p']:.4g} max|SMD|={criteo['max_abs_smd']:.4f}"
    )
    return out
