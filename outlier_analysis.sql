-- Outlier Analysis — Quasar Black Hole Mass Predictions
-- Run with DuckDB: duckdb -c ".read outlier_analysis.sql"
-- Or install: pip install duckdb && python -c "import duckdb; duckdb.sql(open('outlier_analysis.sql').read())"

-- Step 1: Compute residual statistics across the full test set
WITH stats AS (
    SELECT
        AVG(resid_random_forest_regression)             AS mean_resid,
        STDDEV(resid_random_forest_regression)          AS std_resid
    FROM 'portfolio_artifacts/predictions.csv'
),

-- Step 2: Flag quasars whose RF residual exceeds 2 standard deviations
outliers AS (
    SELECT
        p.logFWHM,
        p.logL,
        p.z,
        p.actual,
        p.pred_random_forest_regression                 AS pred_rf,
        p.resid_random_forest_regression                AS resid_rf,
        ABS(p.resid_random_forest_regression)           AS abs_resid,
        ABS(p.resid_random_forest_regression)
            / s.std_resid                               AS z_score,
        p.z_bin,
        p.mass_quartile
    FROM 'portfolio_artifacts/predictions.csv' p
    CROSS JOIN stats s
    WHERE ABS(p.resid_random_forest_regression) > 2 * s.std_resid
)

-- Step 3: Summarise the outlier group
SELECT
    COUNT(*)                                            AS outlier_count,
    ROUND(AVG(abs_resid), 6)                            AS mean_abs_residual,
    ROUND(AVG(actual), 4)                               AS mean_actual_mass,
    ROUND(AVG(pred_rf), 4)                              AS mean_predicted_mass,
    ROUND(AVG(z), 4)                                    AS mean_redshift,
    ROUND(MIN(abs_resid), 6)                            AS min_abs_residual,
    ROUND(MAX(abs_resid), 6)                            AS max_abs_residual
FROM outliers;

-- Step 4: Break outliers down by redshift bin to see where errors cluster
SELECT
    z_bin,
    COUNT(*)                                            AS outlier_count,
    ROUND(AVG(abs_resid), 6)                            AS mean_abs_residual,
    ROUND(AVG(actual), 4)                               AS mean_actual_mass
FROM outliers
GROUP BY z_bin
ORDER BY z_bin;

-- Step 5: Compare model error on outliers vs non-outliers
SELECT
    CASE
        WHEN ABS(resid_random_forest_regression) > 2 * (SELECT STDDEV(resid_random_forest_regression)
                                                         FROM 'portfolio_artifacts/predictions.csv')
        THEN 'outlier'
        ELSE 'normal'
    END                                                 AS group_label,
    COUNT(*)                                            AS quasar_count,
    ROUND(AVG(ABS(resid_random_forest_regression)), 6)  AS rf_mae,
    ROUND(AVG(ABS(resid_linear_regression)), 6)         AS lr_mae,
    ROUND(AVG(actual), 4)                               AS mean_actual_mass,
    ROUND(AVG(z), 4)                                    AS mean_redshift
FROM 'portfolio_artifacts/predictions.csv'
GROUP BY group_label;
