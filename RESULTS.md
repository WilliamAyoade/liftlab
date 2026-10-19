# liftlab results

Python 3.13.7 ; DuckDB 1.5.6 ; machine macOS-26.5-arm64-arm-64bit-Mach-O (Apple M3 Pro, 18 GB RAM) ; data: Criteo Uplift (13,979,592 rows), Hillstrom (64,000 rows)

Date (UTC): 2026-10-19

## M1 Data

users 13,979,592 ; treated 85.00% ; conversion control 0.194% / treated 0.309% ; SRM p 0.9989

Visit rates: control 3.820% / treated 4.854%. Intended assignment probability 0.85. Max |SMD| on f0–f11 = 0.0488.

Hillstrom: 64,000 customers, 3 arms, SRM p = 0.9037.

## M2 Effects (95% CI)

visit lift 1.0342 pp (27.07%) [1.0056, 1.0629] ; conversion lift 0.1152 pp (59.45%) [0.1085, 0.1219] ; delta vs bootstrap SE ratio 0.982

Naive / delta / bootstrap CIs are in `results/ab.json`. Conversion-per-visit uses the delta method.

## M3 CUPED

variance reduction 28.01% ; CI width 0.000621 -> 0.000527 ; equivalent sample size saving 28.01%

CUPED ATE (visit) = 0.006980 vs naive 0.010342. CUPAC variance reduction (visit, sampled) = 32.61%.

## M4 Peeking (400 simulated A/A tests)

false-positive rate: daily peeking 17.00% ; always-valid 1.50% (nominal 5%)

Looks = 14 on 120,000 real Criteo visit outcomes with random A/A labels.

## M5 Uplift

Qini: T-learner 106.5676 ; X-learner 241.6174 ; causal forest 254.6498 ; top-20% captures 74.2% of incremental visits vs 20% random

Held-out Criteo visit sample (250,000 train / 80,000 test). Visit is Criteo's standard uplift label (conversion is ~0.3% and too sparse on the holdout). Best model: causal_forest. Hillstrom (Men's email vs control) Qini in `results/hte.json`.

## M6

tests 8 passed in 1.23s ; pipeline 0.21 min

Power check: 50k/arm MDE = 0.351pp on visit; simulated power 90.4% vs analytic 80.0%.
