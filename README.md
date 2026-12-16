# liftlab

A/B testing toolkit, tested on Criteo's randomized ad trial (14 million users).

**Python · DuckDB SQL · SciPy · scikit-learn**

- **Ads raised visits 27%** (95% CI 26%–28%) vs the control group
- **Daily checking raised false positives from 5% to 17%;** an always-valid test reduced them to 1.5%
- **The 20% of users with the highest predicted response produced 74% of extra visits** (random targeting: 20%)
- **CUPED reduced variance 28%** using pre-experiment data; see the caveat below

![False positives from peeking, and targeting by predicted uplift](results/summary.png)

## Run it

```bash
make test       # 8 unit tests, no data needed
```

Full pipeline: `make data`, `make analyze`, `make results`, `make figure`. Public data, downloaded by script, not stored in the repo.

---

## Analysis

**Question:** Criteo showed ads to 85% of 13,979,592 users and withheld them from 15%. Did the ads work, with what certainty, and who should receive them?

| Step | Finding |
|---|---|
| 1. Check randomization | Treated share 85.00% vs 85% planned (sample-ratio test p = 0.999) |
| 2. Measure the effect | Visits 3.82% → 4.85% (+1.03 percentage points, pp; 95% CI 1.01–1.06). Conversions 0.194% → 0.309% |
| 3. Reduce variance | CUPED reduced variance 28%: the same precision with 28% fewer users |
| 4. Test peeking (early checking) | 400 simulated experiments with no effect, checked daily for 14 days: 17% significant at p < 0.05. Always-valid test (mSPRT): 1.5% |
| 5. Find responders | Top 20% by predicted uplift: 59% of extra visits (T-learner), 71% (X-learner), 74% (causal forest) |
| 6. Plan the next test | Minimum detectable effect at 50k users per arm: 0.35 pp. Simulation detected it 90% of the time vs 80% planned: the calculator is conservative |

**Decision:** ship the ads. Use an always-valid test if results will be checked early. Target with the causal forest. Do not use CUPED's point estimate (see Limitations).

## Limitations

![Plain vs CUPED estimates with 95% intervals](results/effects.png)

- **CUPED shifted the estimate, which it should not do.** The visit effect moved from 1.03 to 0.70 pp, outside the confidence interval. Pre-experiment features are slightly imbalanced between arms (largest standardized difference 0.049), so they may not be independent of treatment. The headline uses the unadjusted difference in means.
- **Uplift targeting failed on the Hillstrom email test:** the top 20% produced 21% of extra visits, equal to random.
- **Subsamples:** effect and CUPED use all 13.9M users; peeking simulations 120,000; uplift models 330,000.
- **Criteo's 12 anonymized features** substitute for pre-experiment data; the dataset has no pre-period.

## Methods

| Step | Method |
|---|---|
| Guardrails (SQL) | Sample-ratio mismatch (chi-square), covariate balance |
| Effects | Difference in means; delta method for ratios, cross-checked by bootstrap (within 2%) |
| Variance reduction | CUPED (Deng et al. 2013) and CUPAC, its machine-learning variant |
| Peeking | mSPRT always-valid p-values (Johari et al. 2017) |
| Uplift | T-learner, X-learner (Künzel et al. 2019), causal forest (Wager and Athey 2018) |
| Power | Analytic minimum detectable effect, checked by simulation |

Full results: [RESULTS.md](RESULTS.md).

## Data

| Dataset | Rows | Design |
|---|---|---|
| [Criteo Uplift v2.1](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) | 13,979,592 | Randomized ad test, 85% treated |
| [Hillstrom email test](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) | 64,000 | Three random arms: men's email, women's email, none |

## Layout

```
sql/           metrics, sample-ratio and balance checks
src/liftlab/   data, SQL layer, A/B, CUPED, sequential, uplift, power, pipeline, figure
tests/         A/A calibration, delta vs bootstrap, CUPED unbiasedness, power
results/       JSON results and figures
```

MIT License.
