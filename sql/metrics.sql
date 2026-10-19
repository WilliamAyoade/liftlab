-- Experiment metrics: conversion, visits, per-user ratios.
-- Criteo: one row per user. Ratio metric is conversions per visit.
SELECT
    treatment,
    COUNT(*) AS n,
    SUM(visit) AS visits,
    SUM(conversion) AS conversions,
    AVG(visit) AS visit_rate,
    AVG(conversion) AS conversion_rate,
    SUM(conversion)::DOUBLE / NULLIF(SUM(visit), 0) AS conv_per_visit
FROM criteo
GROUP BY treatment
ORDER BY treatment;
