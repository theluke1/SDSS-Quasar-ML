# Predicting Black Hole Mass from Quasar Spectra

## Project Snapshot

- **Goal:** Predict cataloged log black hole mass estimates for quasars using SDSS/VizieR spectral features.
- **Dataset:** VizieR quasar catalog loaded from `asu.tsv`.
- **Final modeling table:** 366,756 valid observations and 3 predictors.
- **Target:** `logMBHMgII-S11`, a Mg II-based log black hole mass estimate.
- **Predictors:** `logFWHM`, `logL`, and `z`.
- **Models compared:** Linear regression, polynomial ridge regression, and random forest regression.
- **Best model by RMSE:** Linear Regression with RMSE 0.0000, MAE 0.0000, and R² 1.0000.

## Data Cleaning

| Step | Rows |
|---|---:|
| Raw rows loaded | 526,267 |
| Rows with numeric redshift | 526,265 |
| Complete rows across selected fields | 366,758 |
| Valid rows after physical filters | 366,756 |
| Removed rows | 159,511 |

## Model Results

| model                       |      mse |     rmse |      mae |       r2 |
|:----------------------------|---------:|---------:|---------:|---------:|
| Linear Regression           | 0.000000 | 0.000018 | 0.000015 | 1.000000 |
| Polynomial Ridge Regression | 0.000017 | 0.004131 | 0.002577 | 0.999950 |
| Lasso Regression            | 0.000066 | 0.008101 | 0.006235 | 0.999806 |
| Random Forest Regression    | 0.000651 | 0.025506 | 0.001077 | 0.998077 |

## Feature Importance

| feature   |   importance |      std |
|:----------|-------------:|---------:|
| logFWHM   |     1.263268 | 0.004244 |
| logL      |     0.686936 | 0.002314 |
| z         |     0.000003 | 0.000006 |

## Portfolio Notes

The very strong scores should be interpreted carefully because the target is itself a cataloged virial mass estimate derived from physical quantities closely related to the predictors. In a portfolio presentation, this is best framed as a reproducible modeling and validation exercise rather than a claim of direct physical mass measurement.

Recommended visuals for the portfolio page:

- `eda_correlation_heatmap.png`
- `random_forest_actual_vs_predicted.png`
- `random_forest_residuals.png`
- `permutation_feature_importance.png`
