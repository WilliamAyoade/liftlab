-- Hillstrom SRM inputs. Intended assignment is 1/3 per arm.
SELECT
    segment,
    COUNT(*) AS n
FROM hillstrom
GROUP BY segment
ORDER BY segment;
