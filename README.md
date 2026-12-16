# liftlab

An A/B testing toolkit, tested on Criteo's real randomized ad trial of 14 million users.

**Python · DuckDB SQL · SciPy · scikit-learn**

- **+27% visits from ads,** measured with tight confidence intervals
- **Peeking daily raised false positives from 5% to 17%;** an always-valid test cut them to 1.5%
- **Top 20% by predicted uplift drove 74% of extra visits** (vs 20% for random targeting)
- **28% less noise** using data from before the experiment (CUPED), with a caveat below

![False positives from peeking, and targeting by predicted uplift](results/summary.png)

## Run it

```bash
make test       # 8 unit tests, no data needed
```

Full pipeline: `make data`, `make analyze`, `make results`, `make figure` (both charts). Data is public, downloaded by script, and not stored here.

---

## The case

**Question:** Criteo showed ads to 85% of 13,979,592 users and held back 15%. Did the ads work, how sure are we, and who should see them?

| Step | Finding |
|---|---|
| 1. Check the experiment | Treated share 85.00% vs 85% planned (sample-ratio test p = 0.999). Randomization worked |
| 2. Measure the effect | Visits 3.82% → 4.85% (+1.03 pp, 95% CI 1.01 to 1.06). Conversions 0.194% → 0.309% |
| 3. Reduce noise | CUPED cut variance 28%, like getting 28% more users for free |
| 4. Test peeking | 400 fake experiments with no real effect, checked daily for 14 days: 17% "won" at p < 0.05. An always-valid test (mSPRT): 1.5% |
| 5. Find who responds | Top 20% by predicted uplift: 59% of extra visits (T-learner), 71% (X-learner), 74% (causal forest) |
| 6. Plan the next test | Smallest detectable effect with 50k users per arm: 0.35 pp. Simulation found it 90% of the time vs 80% planned, so the calculator is conservative |

**Decision:** ship the ads. Use an always-valid test if people will check results early. Target with the causal forest. Don't trust CUPED's point estimate here (below).

## Limitations

![Plain vs CUPED estimates with 95% intervals](results/effects.png)

- **CUPED moved the estimate, which it shouldn't.** It changed the visit effect from 1.03 to 0.70 pp, far outside the confidence interval. The pre-experiment features are slightly unbalanced between arms (largest standardized difference 0.049), so they may not be independent of treatment. The plain difference in means is the headline.
- **Uplift targeting failed on the smaller Hillstrom email test:** the top 20% captured 21% of extra visits, no better than random.
- **Samples for heavy steps:** the effect and CUPED use all 13.9M users. Peeking simulations use 120,000 and uplift models 330,000.
- **Criteo's 12 anonymized features** stand in for pre-experiment data, since it has no calendar pre-period.

## Methods

| Step | Method |
|---|---|
| Guardrails (SQL) | Sample-ratio mismatch (chi-square), covariate balance |
| Effects | Difference in means; delta method for ratios, cross-checked by bootstrap (within 2%) |
| Noise reduction | CUPED (Deng et al. 2013), CUPAC |
| Peeking | mSPRT always-valid p-values (Johari et al. 2017) |
| Uplift | T-learner, X-learner (Künzel et al. 2019), causal forest (Wager and Athey 2018) |
| Power | Analytic minimum detectable effect, checked by simulation |

Everything else: [RESULTS.md](RESULTS.md).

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
