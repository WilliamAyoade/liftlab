"""Fill RESULTS.md from results/summary.json."""

from __future__ import annotations

from liftlab.config import ROOT, SUMMARY_PATH
from liftlab.log import log

import json


def _pct(x: float, digits: int = 2) -> str:
    return f"{100 * x:.{digits}f}"


def _num(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}"


def render(summary: dict) -> str:
    meta = summary["meta"]
    m1 = summary["m1"]
    m2 = summary["m2"]
    m3 = summary["m3"]["primary"]
    m4 = summary["m4"]
    m5 = summary["m5"]["criteo"]
    m6 = summary["m6"]
    visit = m2["visit"]
    conv = m2["conversion"]
    models = m5["models"]
    top20 = 100 * m5["top20_best_share"]

    return f"""# liftlab results

Python {meta['python']} ; DuckDB {meta['duckdb']} ; machine {meta['machine']} ; data: Criteo Uplift ({meta['criteo_rows']:,} rows), Hillstrom ({meta['hillstrom_rows']:,} rows)

Date (UTC): {meta['date']}

## M1 Data

users {m1['users']:,} ; treated {_pct(m1['treated_share'])}% ; conversion control {_pct(m1['conversion_control'], 3)}% / treated {_pct(m1['conversion_treated'], 3)}% ; SRM p {m1['srm_p']:.4g}

Visit rates: control {_pct(m1['visit_control'], 3)}% / treated {_pct(m1['visit_treated'], 3)}%. Intended assignment probability {m1['intended_p_treat']:.2f}. Max |SMD| on f0–f11 = {m1['max_abs_smd']:.4f}.

Hillstrom: {meta['hillstrom_rows']:,} customers, 3 arms, SRM p = {summary['m1_hillstrom']['srm_p']:.4g}.

## M2 Effects (95% CI)

visit lift {_num(visit['abs_lift_pp'])} pp ({_pct(visit['rel_lift'])}%) [{_num(100 * visit['ci95'][0])}, {_num(100 * visit['ci95'][1])}] ; conversion lift {_num(conv['abs_lift_pp'])} pp ({_pct(conv['rel_lift'])}%) [{_num(100 * conv['ci95'][0])}, {_num(100 * conv['ci95'][1])}] ; delta vs bootstrap SE ratio {_num(m2['delta_vs_bootstrap_se_ratio'], 3)}

Naive / delta / bootstrap CIs are in `results/ab.json`. Conversion-per-visit uses the delta method.

## M3 CUPED

variance reduction {_pct(m3['variance_reduction'])}% ; CI width {_num(m3['ci_width_naive'], 6)} -> {_num(m3['ci_width_cuped'], 6)} ; equivalent sample size saving {_pct(m3['equivalent_n_saving'])}%

CUPED ATE (visit) = {m3['ate_cuped']:.6f} vs naive {m3['ate_naive']:.6f}. CUPAC variance reduction (visit, sampled) = {_pct(summary['m3']['cupac_visit']['variance_reduction'])}%.

## M4 Peeking ({m4['n_sims']} simulated A/A tests)

false-positive rate: daily peeking {_pct(m4['fpr_peeking'])}% ; always-valid {_pct(m4['fpr_always_valid'])}% (nominal 5%)

Looks = {m4['n_looks']} on {m4['n_users']:,} real Criteo visit outcomes with random A/A labels.

## M5 Uplift

Qini: T-learner {_num(models['t_learner']['qini'])} ; X-learner {_num(models['x_learner']['qini'])} ; causal forest {_num(models['causal_forest']['qini'])} ; top-20% captures {_num(top20, 1)}% of incremental visits vs 20% random

Held-out Criteo visit sample ({m5['n_train']:,} train / {m5['n_test']:,} test). Visit is Criteo's standard uplift label (conversion is ~0.3% and too sparse on the holdout). Best model: {m5['best_model']}. Hillstrom (Men's email vs control) Qini in `results/hte.json`.

## M6

tests {m6['tests']} ; pipeline {_num(m6['pipeline_min'], 2)} min

Power check: 50k/arm MDE = {summary['power']['planned_50k']['mde_pp']:.3f}pp on visit; simulated power {100 * summary['power']['simulation']['empirical_power']:.1f}% vs analytic {100 * summary['power']['analytic_power_at_mde']:.1f}%.
"""


def main() -> None:
    if not SUMMARY_PATH.exists():
        raise FileNotFoundError("results/summary.json missing. Run `make analyze` first.")
    summary = json.loads(SUMMARY_PATH.read_text())
    text = render(summary)
    path = ROOT / "RESULTS.md"
    path.write_text(text)
    log(f"wrote {path}")


if __name__ == "__main__":
    main()
