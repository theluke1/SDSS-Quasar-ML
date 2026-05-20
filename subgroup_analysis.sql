-- Subgroup Analysis — Model Performance by Redshift Bin and Mass Quartile
-- Run with DuckDB: duckdb -c ".read subgroup_analysis.sql"

-- ── By redshift bin ──────────────────────────────────────────────────────────
-- Tests whether model accuracy degrades at higher redshifts.
-- High-z quasars have noisier spectra and stronger K-corrections,
-- so we expect larger errors there.

SELECT
    z_bin,
    COUNT(*)                                                AS quasar_count,
    ROUND(AVG(z), 3)                                        AS mean_z,
    ROUND(AVG(ABS(resid_random_forest_regression)), 6)      AS rf_mae,
    ROUND(AVG(ABS(resid_linear_regression)), 6)             AS lr_mae,
    ROUND(AVG(ABS(resid_polynomial_ridge_regression)), 6)   AS poly_mae,
    ROUND(AVG(ABS(resid_lasso_regression)), 6)              AS lasso_mae,
    ROUND(AVG(actual), 4)                                   AS mean_actual_mass
FROM 'portfolio_artifacts/predictions.csv'
GROUP BY z_bin
ORDER BY z_bin;


-- ── By mass quartile ─────────────────────────────────────────────────────────
-- Tests whether the model is biased toward mid-range masses.
-- Q1 = lowest 25% of black hole masses, Q4 = highest 25%.

SELECT
    mass_quartile,
    COUNT(*)                                                AS quasar_count,
    ROUND(AVG(actual), 4)                                   AS mean_actual_mass,
    ROUND(AVG(ABS(resid_random_forest_regression)), 6)      AS rf_mae,
    ROUND(AVG(ABS(resid_linear_regression)), 6)             AS lr_mae,
    ROUND(AVG(ABS(resid_polynomial_ridge_regression)), 6)   AS poly_mae,
    ROUND(AVG(ABS(resid_lasso_regression)), 6)              AS lasso_mae
FROM 'portfolio_artifacts/predictions.csv'
GROUP BY mass_quartile
ORDER BY mass_quartile;


-- ── By emission line width quartile ──────────────────────────────────────────
-- Wide-line (high logFWHM) quasars are physically different;
-- this checks whether the model handles them equally well.

WITH fwhm_quartiles AS (
    SELECT *,
        NTILE(4) OVER (ORDER BY logFWHM)    AS fwhm_quartile
    FROM 'portfolio_artifacts/predictions.csv'
)
SELECT
    fwhm_quartile,
    COUNT(*)                                                AS quasar_count,
    ROUND(AVG(logFWHM), 4)                                  AS mean_logFWHM,
    ROUND(AVG(ABS(resid_random_forest_regression)), 6)      AS rf_mae,
    ROUND(AVG(ABS(resid_linear_regression)), 6)             AS lr_mae
FROM fwhm_quartiles
GROUP BY fwhm_quartile
ORDER BY fwhm_quartile;


-- ── Model ranking per subgroup ────────────────────────────────────────────────
-- Which model wins in each redshift bin?
-- Useful for showing that no single model dominates everywhere.

SELECT
    z_bin,
    CASE
        WHEN AVG(ABS(resid_linear_regression))
             <= LEAST(
                 AVG(ABS(resid_lasso_regression)),
                 AVG(ABS(resid_polynomial_ridge_regression)),
                 AVG(ABS(resid_random_forest_regression))
             ) THEN 'Linear Regression'
        WHEN AVG(ABS(resid_lasso_regression))
             <= LEAST(
                 AVG(ABS(resid_linear_regression)),
                 AVG(ABS(resid_polynomial_ridge_regression)),
                 AVG(ABS(resid_random_forest_regression))
             ) THEN 'Lasso Regression'
        WHEN AVG(ABS(resid_polynomial_ridge_regression))
             <= LEAST(
                 AVG(ABS(resid_linear_regression)),
                 AVG(ABS(resid_lasso_regression)),
                 AVG(ABS(resid_random_forest_regression))
             ) THEN 'Polynomial Ridge'
        ELSE 'Random Forest'
    END                                                     AS best_model,
    ROUND(LEAST(
        AVG(ABS(resid_linear_regression)),
        AVG(ABS(resid_lasso_regression)),
        AVG(ABS(resid_polynomial_ridge_regression)),
        AVG(ABS(resid_random_forest_regression))
    ), 6)                                                   AS winning_mae
FROM 'portfolio_artifacts/predictions.csv'
GROUP BY z_bin
ORDER BY z_bin;
