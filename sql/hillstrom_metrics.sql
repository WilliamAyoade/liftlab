-- Hillstrom 3-arm email experiment metrics.
SELECT
    segment,
    COUNT(*) AS n,
    AVG(visit) AS visit_rate,
    AVG(conversion) AS conversion_rate,
    AVG(spend) AS spend
FROM hillstrom
GROUP BY segment
ORDER BY segment;
