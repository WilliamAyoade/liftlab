"""Heterogeneous treatment effects: T-learner, X-learner, causal forest, Qini."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.model_selection import train_test_split

from liftlab.config import HTE_TEST_N, HTE_TRAIN_N, RESULTS_DIR, SEED
from liftlab.data import connect
from liftlab.log import log


def qini_curve(y: np.ndarray, t: np.ndarray, score: np.ndarray) -> np.ndarray:
    order = np.argsort(-score)
    y = y[order]
    t = t[order]
    n_t = np.cumsum(t)
    n_c = np.cumsum(1 - t)
    conv_t = np.cumsum(y * t)
    conv_c = np.cumsum(y * (1 - t))
    with np.errstate(divide="ignore", invalid="ignore"):
        qini = conv_t - np.where(n_c > 0, conv_c * (n_t / np.maximum(n_c, 1)), 0.0)
    return qini


def qini_coefficient(y: np.ndarray, t: np.ndarray, score: np.ndarray) -> float:
    """Area between the Qini curve and the random baseline, scaled by n."""
    qini = qini_curve(y, t, score)
    n = len(qini)
    if n < 2:
        return 0.0
    random = np.linspace(0.0, qini[-1], n)
    # trapezoidal area between curves
    auqc = float(np.trapezoid(qini - random, dx=1.0 / n))
    return auqc


def topk_incremental(y: np.ndarray, t: np.ndarray, score: np.ndarray, frac: float = 0.2) -> dict:
    qini = qini_curve(y, t, score)
    k = max(int(frac * len(qini)) - 1, 0)
    captured = float(qini[k])
    total = float(qini[-1])
    share = captured / total if total != 0 else 0.0
    return {
        "frac": frac,
        "incremental_top": captured,
        "incremental_all": total,
        "share_of_incremental": share,
        "random_share": frac,
    }


def t_learner(x_tr, y_tr, t_tr, x_te, seed: int = SEED) -> np.ndarray:
    m1 = HistGradientBoostingRegressor(max_depth=5, max_iter=80, learning_rate=0.08, random_state=seed)
    m0 = HistGradientBoostingRegressor(max_depth=5, max_iter=80, learning_rate=0.08, random_state=seed)
    m1.fit(x_tr[t_tr == 1], y_tr[t_tr == 1])
    m0.fit(x_tr[t_tr == 0], y_tr[t_tr == 0])
    return m1.predict(x_te) - m0.predict(x_te)


def x_learner(x_tr, y_tr, t_tr, x_te, p_treat: float, seed: int = SEED) -> np.ndarray:
    m1 = HistGradientBoostingRegressor(max_depth=5, max_iter=80, learning_rate=0.08, random_state=seed)
    m0 = HistGradientBoostingRegressor(max_depth=5, max_iter=80, learning_rate=0.08, random_state=seed)
    m1.fit(x_tr[t_tr == 1], y_tr[t_tr == 1])
    m0.fit(x_tr[t_tr == 0], y_tr[t_tr == 0])
    d1 = y_tr[t_tr == 1] - m0.predict(x_tr[t_tr == 1])
    d0 = m1.predict(x_tr[t_tr == 0]) - y_tr[t_tr == 0]
    tau1 = HistGradientBoostingRegressor(max_depth=5, max_iter=80, learning_rate=0.08, random_state=seed)
    tau0 = HistGradientBoostingRegressor(max_depth=5, max_iter=80, learning_rate=0.08, random_state=seed)
    tau1.fit(x_tr[t_tr == 1], d1)
    tau0.fit(x_tr[t_tr == 0], d0)
    g = p_treat
    return g * tau0.predict(x_te) + (1 - g) * tau1.predict(x_te)


def causal_forest(x_tr, y_tr, t_tr, x_te, p_treat: float, seed: int = SEED) -> np.ndarray:
    """R-learner forest with known propensity (grf-style, Wager & Athey / Nie-Wager).

    Y* = (Y - m̂(X)) * (T - p) / (p(1-p)), with m̂ a cross-fit outcome model.
    With randomized p constant, this is an honest-ish CATE forest.
    """
    m = HistGradientBoostingRegressor(max_depth=4, max_iter=60, learning_rate=0.08, random_state=seed)
    m.fit(x_tr, y_tr)
    resid = y_tr - m.predict(x_tr)
    y_star = resid * (t_tr - p_treat) / (p_treat * (1 - p_treat))
    forest = RandomForestRegressor(
        n_estimators=80,
        max_depth=8,
        min_samples_leaf=80,
        max_features="sqrt",
        n_jobs=-1,
        random_state=seed,
    )
    forest.fit(x_tr, y_star)
    return forest.predict(x_te)


def _eval_models(x_tr, y_tr, t_tr, x_te, y_te, t_te, p_treat: float) -> dict:
    log("fitting T-learner")
    t_hat = t_learner(x_tr, y_tr, t_tr, x_te)
    log("fitting X-learner")
    x_hat = x_learner(x_tr, y_tr, t_tr, x_te, p_treat)
    log("fitting causal forest (R-learner RF)")
    cf_hat = causal_forest(x_tr, y_tr, t_tr, x_te, p_treat)

    def pack(name: str, score: np.ndarray) -> dict:
        return {
            "qini": qini_coefficient(y_te, t_te, score),
            "top20": topk_incremental(y_te, t_te, score, 0.2),
            "mean_pred_uplift": float(np.mean(score)),
        }

    models = {
        "t_learner": pack("t_learner", t_hat),
        "x_learner": pack("x_learner", x_hat),
        "causal_forest": pack("causal_forest", cf_hat),
    }
    best = max(models.items(), key=lambda kv: kv[1]["qini"])
    return {
        "models": models,
        "best_model": best[0],
        "top20_best_share": best[1]["top20"]["share_of_incremental"],
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "p_treat": p_treat,
    }


def _criteo_hte(con) -> dict:
    n = HTE_TRAIN_N + HTE_TEST_N
    log(f"sampling {n:,} Criteo rows for HTE")
    df = con.execute(
        f"""
        SELECT f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11,
               visit AS y, treatment AS t
        FROM criteo
        USING SAMPLE {n} ROWS (reservoir, {SEED})
        """
    ).fetchdf()
    x = df.drop(columns=["y", "t"]).to_numpy(dtype=float)
    y = df["y"].to_numpy(dtype=float)
    t = df["t"].to_numpy(dtype=int)
    x_tr, x_te, y_tr, y_te, t_tr, t_te = train_test_split(
        x, y, t, test_size=HTE_TEST_N / n, random_state=SEED, stratify=t
    )
    p = float(t_tr.mean())
    out = _eval_models(x_tr, y_tr, t_tr, x_te, y_te, t_te, p)
    out["dataset"] = "criteo_visit"
    return out


def _hillstrom_features(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Men's email vs no email (classic binary targeting problem).
    sub = df[df["segment"].isin(["Mens E-Mail", "No E-Mail"])].copy()
    sub["t"] = (sub["segment"] == "Mens E-Mail").astype(int)
    cats = pd.get_dummies(sub[["zip_code", "channel", "history_segment"]], drop_first=True)
    num = sub[["recency", "history", "mens", "womens", "newbie"]].astype(float)
    x = pd.concat([num.reset_index(drop=True), cats.reset_index(drop=True)], axis=1).to_numpy(dtype=float)
    y = sub["visit"].to_numpy(dtype=float)
    t = sub["t"].to_numpy(dtype=int)
    return x, y, t


def _hillstrom_hte(con) -> dict:
    df = con.execute("SELECT * FROM hillstrom").fetchdf()
    x, y, t = _hillstrom_features(df)
    x_tr, x_te, y_tr, y_te, t_tr, t_te = train_test_split(
        x, y, t, test_size=0.3, random_state=SEED, stratify=t
    )
    p = float(t_tr.mean())
    out = _eval_models(x_tr, y_tr, t_tr, x_te, y_te, t_te, p)
    out["dataset"] = "hillstrom_mens_vs_control_visit"
    return out


def analyze() -> dict:
    con = connect(read_only=True)
    criteo = _criteo_hte(con)
    hill = _hillstrom_hte(con)
    con.close()
    out = {"criteo": criteo, "hillstrom": hill}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "hte.json").write_text(json.dumps(out, indent=2))
    m = criteo["models"]
    log(
        f"Criteo Qini T={m['t_learner']['qini']:.4f} "
        f"X={m['x_learner']['qini']:.4f} "
        f"CF={m['causal_forest']['qini']:.4f} "
        f"top20={100 * criteo['top20_best_share']:.1f}%"
    )
    return out
