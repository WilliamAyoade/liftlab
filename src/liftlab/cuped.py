"""CUPED (Deng et al. 2013) and optional CUPAC variance reduction."""

from __future__ import annotations

import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

from liftlab.ab import ci
from liftlab.config import (
    CRITEO_FEATURES,
    CUPAC_EVAL_N,
    CUPAC_TRAIN_N,
    RESULTS_DIR,
    SEED,
)
from liftlab.data import connect
from liftlab.log import log


def _moment_sql(features: list[str], outcome: str) -> str:
    """One-pass sufficient statistics for multivariate CUPED."""
    parts = [
        "COUNT(*) AS n",
        "SUM(treatment) AS n_t",
        f"AVG({outcome}) AS y",
        f"AVG(CASE WHEN treatment = 1 THEN {outcome} END) AS y_t",
        f"AVG(CASE WHEN treatment = 0 THEN {outcome} END) AS y_c",
        f"VAR_SAMP({outcome}) AS var_y",
        f"AVG({outcome} * {outcome}) AS y2",
    ]
    for i, f in enumerate(features):
        parts.append(f"AVG({f}) AS x{i}")
        parts.append(f"AVG(CASE WHEN treatment = 1 THEN {f} END) AS xt{i}")
        parts.append(f"AVG(CASE WHEN treatment = 0 THEN {f} END) AS xc{i}")
        parts.append(f"AVG({f} * {outcome}) AS xy{i}")
        parts.append(f"AVG({f} * {f}) AS x2_{i}")
        for j in range(i + 1, len(features)):
            parts.append(f"AVG({f} * {features[j]}) AS xx_{i}_{j}")
    return f"SELECT {', '.join(parts)} FROM criteo"


def cuped_from_moments(row: dict, k: int) -> dict:
    n = int(row["n"])
    n_t = int(row["n_t"])
    n_c = n - n_t
    y = float(row["y"])
    y_t = float(row["y_t"])
    y_c = float(row["y_c"])
    var_y = float(row["var_y"])
    mu = np.array([float(row[f"x{i}"]) for i in range(k)])
    mu_t = np.array([float(row[f"xt{i}"]) for i in range(k)])
    mu_c = np.array([float(row[f"xc{i}"]) for i in range(k)])
    exy = np.array([float(row[f"xy{i}"]) for i in range(k)])
    exx = np.zeros((k, k))
    for i in range(k):
        exx[i, i] = float(row[f"x2_{i}"])
        for j in range(i + 1, k):
            v = float(row[f"xx_{i}_{j}"])
            exx[i, j] = v
            exx[j, i] = v
    # Cov(X), Cov(X, Y)
    sigma = exx - np.outer(mu, mu)
    cov_xy = exy - mu * y
    # standardize for a stable inverse
    std = np.sqrt(np.clip(np.diag(sigma), 1e-12, None))
    sigma_n = sigma / np.outer(std, std)
    cov_n = cov_xy / std
    ridge = 1e-8 * np.eye(k)
    theta_n = np.linalg.solve(sigma_n + ridge, cov_n)
    theta = theta_n / std
    r2 = float(cov_xy @ theta / var_y) if var_y > 0 else 0.0
    r2 = float(np.clip(r2, 0.0, 0.999))
    var_cv = var_y * (1.0 - r2)
    ate = (y_t - y_c) - float(theta @ (mu_t - mu_c))
    se_naive = float(np.sqrt(var_y * (1 / n_t + 1 / n_c)))
    se_cv = float(np.sqrt(var_cv * (1 / n_t + 1 / n_c)))
    ci_naive = ci(y_t - y_c, se_naive)
    ci_cv = ci(ate, se_cv)
    width_naive = ci_naive[1] - ci_naive[0]
    width_cv = ci_cv[1] - ci_cv[0]
    var_reduction = 1.0 - var_cv / var_y if var_y else 0.0
    return {
        "ate_naive": y_t - y_c,
        "ate_cuped": ate,
        "se_naive": se_naive,
        "se_cuped": se_cv,
        "var_y": var_y,
        "var_cuped": var_cv,
        "r2": r2,
        "variance_reduction": var_reduction,
        "ci_naive": list(ci_naive),
        "ci_cuped": list(ci_cv),
        "ci_width_naive": width_naive,
        "ci_width_cuped": width_cv,
        "equivalent_n_saving": var_reduction,
        "n_t": n_t,
        "n_c": n_c,
        "theta": theta.tolist(),
    }


def _cuped_outcome(con, outcome: str) -> dict:
    sql = _moment_sql(CRITEO_FEATURES, outcome)
    rec = con.execute(sql).fetchdf().iloc[0].to_dict()
    out = cuped_from_moments(rec, len(CRITEO_FEATURES))
    out["outcome"] = outcome
    return out


def _cupac(con, outcome: str) -> dict:
    """ML-predicted covariate (CUPAC) on held-out Criteo samples."""
    feats = ", ".join(CRITEO_FEATURES)
    train = con.execute(
        f"""
        SELECT {feats}, {outcome} AS y, treatment
        FROM criteo
        USING SAMPLE {CUPAC_TRAIN_N} ROWS (reservoir, {SEED})
        """
    ).fetchdf()
    eval_df = con.execute(
        f"""
        SELECT {feats}, {outcome} AS y, treatment
        FROM criteo
        USING SAMPLE {CUPAC_EVAL_N} ROWS (reservoir, {SEED + 1})
        """
    ).fetchdf()
    model = HistGradientBoostingRegressor(
        max_depth=4,
        max_iter=80,
        learning_rate=0.08,
        random_state=SEED,
    )
    x_cols = CRITEO_FEATURES
    model.fit(train[x_cols], train["y"])
    pred = model.predict(eval_df[x_cols])
    y = eval_df["y"].to_numpy(dtype=float)
    t = eval_df["treatment"].to_numpy(dtype=int)
    # CUPED with the single predicted covariate
    pred_c = pred - pred.mean()
    y_c = y - y.mean()
    var_x = float(np.dot(pred_c, pred_c) / (len(pred) - 1))
    cov = float(np.dot(pred_c, y_c) / (len(pred) - 1))
    theta = cov / var_x if var_x > 0 else 0.0
    y_cv = y - theta * (pred - pred.mean())
    ate_naive = y[t == 1].mean() - y[t == 0].mean()
    ate_cv = y_cv[t == 1].mean() - y_cv[t == 0].mean()
    var_y = float(y.var(ddof=1))
    var_cv = float(y_cv.var(ddof=1))
    n_t, n_c = int((t == 1).sum()), int((t == 0).sum())
    return {
        "outcome": outcome,
        "n_train": int(len(train)),
        "n_eval": int(len(eval_df)),
        "ate_naive": float(ate_naive),
        "ate_cupac": float(ate_cv),
        "variance_reduction": float(1 - var_cv / var_y) if var_y else 0.0,
        "se_naive": float(np.sqrt(var_y * (1 / n_t + 1 / n_c))),
        "se_cupac": float(np.sqrt(var_cv * (1 / n_t + 1 / n_c))),
        "theta": float(theta),
    }


def analyze() -> dict:
    con = connect(read_only=True)
    log("CUPED on full Criteo via sufficient statistics")
    visit = _cuped_outcome(con, "visit")
    conv = _cuped_outcome(con, "conversion")
    log("CUPAC (HistGBM predicted covariate) on Criteo samples")
    cupac_visit = _cupac(con, "visit")
    con.close()
    out = {
        "visit": visit,
        "conversion": conv,
        "cupac_visit": cupac_visit,
        "primary": visit,
    }
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "cuped.json").write_text(json.dumps(out, indent=2))
    log(
        f"CUPED visit variance reduction {100 * visit['variance_reduction']:.2f}% "
        f"CI width {visit['ci_width_naive']:.6f} -> {visit['ci_width_cuped']:.6f}"
    )
    return out


def cuped_ate(y: np.ndarray, w: np.ndarray, x: np.ndarray) -> dict:
    """CUPED ATE used by unit tests (in-memory, multivariate)."""
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=int)
    x = np.asarray(x, dtype=float)
    if x.ndim == 1:
        x = x.reshape(-1, 1)
    x = x - x.mean(axis=0)
    y_c = y - y.mean()
    xtx = x.T @ x
    xty = x.T @ y_c
    theta = np.linalg.solve(xtx + 1e-8 * np.eye(x.shape[1]), xty)
    y_cv = y - x @ theta
    ate = float(y_cv[w == 1].mean() - y_cv[w == 0].mean())
    ate_naive = float(y[w == 1].mean() - y[w == 0].mean())
    return {
        "ate_cuped": ate,
        "ate_naive": ate_naive,
        "var_naive": float(y.var(ddof=1)),
        "var_cuped": float(y_cv.var(ddof=1)),
    }
