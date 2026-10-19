-- Sample-ratio mismatch inputs. Chi-square is computed in Python
-- against the documented assignment probability (Criteo: 0.85 treated).
SELECT
    SUM(CASE WHEN treatment = 1 THEN 1 ELSE 0 END) AS n_treated,
    SUM(CASE WHEN treatment = 0 THEN 1 ELSE 0 END) AS n_control,
    COUNT(*) AS n
FROM criteo;
