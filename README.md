# Predicting Quasar Black Hole Mass from Spectral Features

**[Live App →](https://theluke1-sdss-ml.streamlit.app)** &nbsp;|&nbsp; **[Technical Report →](quasar_ml_report.pdf)** &nbsp;|&nbsp; **[Notebook →](quasar_pipeline.ipynb)**

---

**Can supervised machine learning rediscover a known astrophysical formula from data — without being told the formula?**

This project trains four regression models on 366,000 quasar observations from the Sloan Digital Sky Survey (SDSS) and shows that linear regression recovers the known virial mass calibration exponent to **seven significant figures** (`1.9999998 ≈ 2.0`). It also builds an interactive Streamlit app for live predictions.

---

## The Science in One Paragraph

Astronomers estimate black hole masses using the **virial formula** — a relationship derived from decades of reverberation mapping studies. It says:

```
log(M_BH) = A + 2.0 × log(FWHM) + 0.5 × log(L)
```

Where `FWHM` is the width of a specific emission line in the quasar's spectrum (how fast the gas around the black hole is moving) and `L` is the luminosity of the quasar near that line (which sets the physical scale of the emitting region). The question this project asks: *if you give a machine learning model these measurements from 366,000 quasars — but no knowledge of the formula — will it learn the same relationship?* The answer is yes, to remarkable precision.

---

## Results at a Glance

| Model | RMSE (log M☉) | R² | Key insight |
|---|---|---|---|
| **Linear Regression** | `1.79 × 10⁻⁵` | `0.999999999` | Recovers the virial formula exactly |
| Polynomial Ridge | `4.13 × 10⁻³` | `0.999950` | Second-order terms don't improve a linear truth |
| Lasso | `8.10 × 10⁻³` | `0.999806` | Correctly zeros out the redshift coefficient |
| Random Forest | `2.55 × 10⁻²` | `0.998077` | Best expressive power but worst fit — a linear step function can't represent a line exactly |

**Recovered coefficients (Linear Regression vs. Vestergaard & Osmer 2009):**

| Feature | ML Learned | Known Formula | Match |
|---|---|---|---|
| log FWHM | `1.9999998` | `2.0000` | Exact (7 sig figs) |
| log L | `0.620` | `0.500` | Unit offset — see Discussion |
| Redshift z | `1.16 × 10⁻⁷` | `0` (not in formula) | Effectively zero |

---

## Project Structure

```
.
├── quasar_pipeline.ipynb      # Full analysis notebook — run this first
├── app.py                     # Interactive Streamlit app
├── quasar_data.csv            # Cleaned 366K-quasar dataset (preprocessed)
├── asu.tsv                    # Raw VizieR/Shen 2011 catalog
├── DR14Q_v4_4.fits            # SDSS DR14 FITS catalog (Track B)
├── portfolio_artifacts/       # Saved figures, metrics CSVs, trained models
│   ├── models/                # Serialized sklearn models (joblib .pkl)
│   ├── cv_results.csv         # 5-fold cross-validation metrics
│   ├── model_results.csv      # Hold-out test set metrics
│   ├── predictions.csv        # Per-quasar predictions + residuals
│   ├── coefficient_recovery.csv
│   └── *.png                  # All figures
├── report_figures/            # High-res figures for the LaTeX report
├── quasar_ml_report.pdf       # Full technical report (LaTeX)
├── outlier_analysis.sql       # DuckDB SQL: 2σ outlier diagnosis
└── subgroup_analysis.sql      # DuckDB SQL: error breakdown by redshift/mass
```

---

## Notebook Walkthrough

The notebook (`quasar_pipeline.ipynb`) runs the full analysis end-to-end. Here's what each section does and why.

### Section 0 — The Science
Background on quasars and black hole mass estimation. Explains the virial theorem in plain terms. Frames the ML question: formula recovery, not black-box prediction.

### Section 1 — Data Loading & Cleaning
Loads the raw catalog (`asu.tsv`, ~526K rows from VizieR/Shen 2011). Applies four sequential filters:
1. Parseable numeric redshift
2. Complete rows (all required columns present)
3. Physical validity: FWHM > 0, mass estimate > 0

Exits with **366,000 quasars** and three features (`logFWHM`, `logL`, `z`). The log transformation is applied to FWHM and luminosity because the virial formula is a log-log power law — this makes the relationship linear, which is what regression expects.

### Section 2 — Exploratory Data Analysis (EDA)
Four plots:
- Distribution of log black hole mass (~Gaussian, centered near 8.5 solar masses)
- log FWHM vs. log mass scatter (strong positive correlation)
- log luminosity vs. log mass scatter (strong positive correlation)
- Correlation heatmap: confirms both spectral features correlate with mass; redshift is weaker and disappears in a multivariate model

### Section 3 — Virial Formula Recovery
Trains a bare linear regression and inspects the learned coefficients. **This is the central scientific result.** The FWHM exponent comes out to `1.9999998` — seven significant figures — matching Vestergaard & Osmer (2009). Redshift gets a coefficient of `~10⁻⁷`, effectively zero.

### Section 4a — Four Model Comparison
Trains and 5-fold cross-validates all four models on the 80/20 split. Each model is chosen to test a different hypothesis:

- **Linear Regression** — baseline; expected to win because the data-generating process is linear
- **Lasso (L1)** — tests whether a sparse model drops redshift automatically (it does)
- **Polynomial Ridge (L2 + degree-2 features)** — tests whether cross-terms (FWHM × L) improve on the linear formula
- **Random Forest** — tests whether there's any nonlinear residual structure the linear formula misses

The result: **simpler wins.** Linear regression achieves RMSE four orders of magnitude lower than Random Forest. This is not a failure of the ensemble — it's the correct result when the true relationship is linear. A step-function approximation cannot represent a straight line exactly.

### Section 4b — Track B: Photometric Prediction
A second, harder problem: predicting quasar optical luminosity from **SDSS imaging colors alone** (no spectrum required). This matters because the Vera Rubin Observatory / LSST will image ~10 billion objects but spectroscopically confirm only a fraction. Features: `u−g`, `g−r`, `r−i`, `i−z` color differences + redshift. Target: absolute i-band magnitude (`MI`).

This is a genuinely noisy prediction problem — unlike Track A, colors don't encode luminosity algebraically, so models actually have to learn a statistical relationship. R² here is ~0.85–0.90, reflecting real prediction uncertainty.

### Section 4c — Learning Curves
Plots R² as a function of training set size for each model. **All Track A curves are flat from the very first point** — this is expected. Linear regression finds the exact formula with ~400 quasars; adding more data doesn't improve a model that already has the exact answer. Track B (photometric) would show classic convergence behavior because that's a genuinely hard problem.

### Section 5 — Residual Analysis
Examines where models fail:
- Linear Regression residuals: near-zero spike (std = `1.79 × 10⁻⁵ log M☉`)
- Random Forest residuals: symmetric, ~0.026 dex, no directional bias
- Residuals vs. redshift: no systematic trend, confirming the model doesn't degrade at high-z

### Section 6 — SQL Subgroup Analysis
Two DuckDB queries run directly on `predictions.csv`:
- `subgroup_analysis.sql`: breaks down MAE by redshift bin and black hole mass quartile — tests whether errors concentrate at the extremes of the population
- `outlier_analysis.sql`: flags quasars whose Random Forest residual exceeds 2σ and compares their properties to the non-outlier majority

This adds a data-engineering layer to the project and tests the hypothesis that model errors are uniformly distributed (they are, mostly — small elevation at very high-z where spectra are noisier).

### Section 7 — Export
Saves all artifacts to `portfolio_artifacts/`: trained models (`.pkl`), metric CSVs, figure PNGs, and a JSON of learning curve data. These are loaded by the Streamlit app.

---

## How to Run

### 1. Run the analysis notebook
Open in Jupyter Lab (most reliable vs. VSCode kernel issues):
```bash
jupyter lab
```
Then open `quasar_pipeline.ipynb` → Run → Run All Cells. Expect 5–10 minutes (Random Forest is the slow step).

### 2. Run the Streamlit app
```bash
streamlit run app.py
```
If `portfolio_artifacts/models/` doesn't exist yet (notebook not run), the app retrains all models from `quasar_data.csv` at startup — this takes a few minutes, then caches for the session.

### 3. SQL diagnostics (optional)
Requires [DuckDB](https://duckdb.org/):
```bash
duckdb < subgroup_analysis.sql
duckdb < outlier_analysis.sql
```

---

## Why the Model Ranking Makes Sense

Linear Regression outperforms Random Forest by four orders of magnitude in RMSE. This is counterintuitive from a general ML perspective ("more complexity = better") but is exactly what the physics predicts:

- The target is a **linear function** of log-transformed inputs
- OLS finds this exact function; more expressive models introduce approximation costs
- Random Forest uses a piecewise-constant ensemble — it *interpolates* between training points rather than extrapolating the true line, which is why it can't reach R² = 1.0
- Lasso correctly zeros out redshift via L1 geometry: the L1 constraint surface has corners at coordinate axes, where the optimum lands when a feature carries no predictive information

The key lesson: **model complexity should match the complexity of the underlying process.**

---

## Tech Stack

| Tool | Role |
|---|---|
| Python 3.13 | Core language |
| pandas, NumPy | Data loading and manipulation |
| scikit-learn | All four regression models, cross-validation, permutation importance |
| astropy | FITS catalog loading (Track B) |
| matplotlib | All figures |
| Streamlit | Interactive web app |
| DuckDB | SQL subgroup diagnostics |
| R + FITSio | Initial catalog exploration |
| joblib | Model serialization |

---

## Data Sources

- **Track A:** Shen et al. 2011 SDSS DR14 quasar value-added catalog via [VizieR](https://vizier.cds.unistra.fr/) (`asu.tsv`)
- **Track B:** SDSS DR14Q FITS catalog (`DR14Q_v4_4.fits`, 526K quasars)
- **Virial calibration:** Vestergaard & Osmer 2009, *The Astrophysical Journal*, 699, 800–816

---

## Author

**Luke Rapley** — Physics + MBS Analytics (AI & Data Science)
