-- Pre-treatment covariate balance (standardized mean differences).
-- Criteo has no calendar pre-period; f0–f11 are the pre-treatment features.
SELECT
    '{feature}' AS feature,
    AVG(CASE WHEN treatment = 1 THEN {feature} END) AS mean_t,
    AVG(CASE WHEN treatment = 0 THEN {feature} END) AS mean_c,
    VAR_SAMP(CASE WHEN treatment = 1 THEN {feature} END) AS var_t,
    VAR_SAMP(CASE WHEN treatment = 0 THEN {feature} END) AS var_c
FROM criteo;
