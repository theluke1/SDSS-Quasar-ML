from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate, learning_curve, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


PROJECT_DIR = Path(__file__).resolve().parent
RAW_DATA_PATH = PROJECT_DIR / "asu.tsv"
OUTPUT_DIR = PROJECT_DIR / "portfolio_artifacts"
OUTPUT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2


def savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / name, dpi=180)
    plt.close()


def plot_synthetic_spectrum() -> None:
    """Stylized quasar UV spectrum showing the Mg II emission line."""
    def gaussian(x: np.ndarray, center: float, fwhm_ang: float, height: float) -> np.ndarray:
        sigma = fwhm_ang / (2 * np.sqrt(2 * np.log(2)))
        return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)

    wl = np.linspace(2000, 5000, 3000)
    continuum = (wl / 3000) ** (-1.5)
    continuum = continuum / continuum.max()
    spectrum = continuum + gaussian(wl, 2798, 80, 0.55) + gaussian(wl, 4861, 40, 0.14)

    plt.figure(figsize=(10, 4))
    plt.plot(wl, spectrum, color="#2166ac", lw=1.4, label="Modeled quasar flux")
    plt.fill_between(wl, 0, spectrum, alpha=0.1, color="#2166ac")
    plt.axvline(2798, color="#d62728", lw=1.8, ls="--", label="Mg II 2798 Ang")
    plt.annotate(
        "Mg II 2798 Ang\nFWHM = line width\nused as ML feature",
        xy=(2798, 0.98), xytext=(3250, 1.06),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.5),
        color="#d62728", fontsize=9.5, va="top",
    )
    plt.xlabel("Rest-frame wavelength (Ang)", fontsize=12)
    plt.ylabel("Normalized flux", fontsize=12)
    plt.title("Stylized Quasar UV Spectrum — The Mg II Emission Line", fontsize=13)
    plt.xlim(2000, 5000)
    plt.ylim(0, 1.35)
    plt.legend(fontsize=10, loc="upper right")
    savefig("eda_quasar_spectrum.png")


def load_and_clean_data() -> tuple[pd.DataFrame, dict[str, int]]:
    raw = pd.read_csv(RAW_DATA_PATH, sep="\t", comment="#", low_memory=False)
    starting_rows = len(raw)

    raw = raw[pd.to_numeric(raw["z"], errors="coerce").notna()].copy()
    numeric_rows = len(raw)

    cols = ["z", "logL3000", "FWHMMgII-BR", "logMBHMgII-S11"]
    for col in cols:
        raw[col] = pd.to_numeric(raw[col], errors="coerce")

    model_df = raw[cols].dropna().copy()
    complete_rows = len(model_df)

    model_df = model_df[
        (model_df["FWHMMgII-BR"] > 0)
        & (model_df["logMBHMgII-S11"] > 0)
    ].copy()
    valid_rows = len(model_df)

    model_df["logFWHM"] = np.log10(model_df["FWHMMgII-BR"])
    model_df["logL"] = model_df["logL3000"]
    model_df = model_df[["logFWHM", "logL", "z", "logMBHMgII-S11"]]

    counts = {
        "starting_rows": starting_rows,
        "numeric_redshift_rows": numeric_rows,
        "complete_feature_rows": complete_rows,
        "valid_model_rows": valid_rows,
        "removed_rows": starting_rows - valid_rows,
    }
    return model_df, counts


def evaluate_model(name: str, model, X_test: pd.DataFrame, y_test: pd.Series) -> dict[str, float | str]:
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    return {
        "model": name,
        "mse": mse,
        "rmse": np.sqrt(mse),
        "mae": mean_absolute_error(y_test, y_pred),
        "r2": r2_score(y_test, y_pred),
    }


def plot_actual_vs_predicted(name: str, model, X_test: pd.DataFrame, y_test: pd.Series, filename: str) -> None:
    y_pred = model.predict(X_test)
    low = min(y_test.min(), y_pred.min())
    high = max(y_test.max(), y_pred.max())

    plt.figure(figsize=(6, 5))
    plt.scatter(y_test, y_pred, alpha=0.45, s=16)
    plt.plot([low, high], [low, high], "k--", lw=1.5)
    plt.xlabel("Actual log black hole mass")
    plt.ylabel("Predicted log black hole mass")
    plt.title(f"Actual vs Predicted ({name})")
    savefig(filename)


def plot_residuals(name: str, model, X_test: pd.DataFrame, y_test: pd.Series, filename: str) -> None:
    y_pred = model.predict(X_test)
    residuals = y_test - y_pred

    plt.figure(figsize=(6, 4))
    plt.scatter(y_pred, residuals, alpha=0.45, s=16)
    plt.axhline(0, color="black", linestyle="--", linewidth=1.2)
    plt.xlabel("Predicted log black hole mass")
    plt.ylabel("Residual (actual - predicted)")
    plt.title(f"Residuals ({name})")
    savefig(filename)


def create_eda_plots(df_model: pd.DataFrame) -> None:
    plt.figure(figsize=(6, 4))
    plt.hist(df_model["logMBHMgII-S11"], bins=45, color="#1f77b4", alpha=0.85)
    plt.xlabel("log black hole mass")
    plt.ylabel("Quasar count")
    plt.title("Distribution of Black Hole Mass Estimates")
    savefig("eda_mass_distribution.png")

    plt.figure(figsize=(6, 4))
    plt.scatter(df_model["logFWHM"], df_model["logMBHMgII-S11"], alpha=0.25, s=10)
    plt.xlabel("log FWHM Mg II")
    plt.ylabel("log black hole mass")
    plt.title("Emission Line Width vs Black Hole Mass")
    savefig("eda_fwhm_vs_mass.png")

    plt.figure(figsize=(6, 4))
    plt.scatter(df_model["logL"], df_model["logMBHMgII-S11"], alpha=0.25, s=10)
    plt.xlabel("log L3000")
    plt.ylabel("log black hole mass")
    plt.title("Luminosity vs Black Hole Mass")
    savefig("eda_luminosity_vs_mass.png")

    plt.figure(figsize=(6, 4))
    plt.hist(df_model["z"], bins=55, color="#9467bd", alpha=0.85, edgecolor="white", lw=0.3)
    plt.xlabel("Redshift z")
    plt.ylabel("Quasar count")
    plt.title("Redshift Distribution")
    savefig("eda_redshift_distribution.png")

    corr = df_model.corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    image = ax.imshow(corr, cmap="viridis", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(corr.columns)), corr.columns)
    for row in range(len(corr.columns)):
        for col in range(len(corr.columns)):
            ax.text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title("Feature Correlation Heatmap")
    savefig("eda_correlation_heatmap.png")


def run_cross_validation(
    models: dict,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """5-fold CV for each model; returns mean summary and per-fold scores."""
    cv_scoring = ["neg_mean_squared_error", "neg_mean_absolute_error", "r2"]
    rows = []
    fold_rows = []
    for name, model in models.items():
        scores = cross_validate(model, X, y, cv=cv, scoring=cv_scoring)
        rmse_folds = np.sqrt(-scores["test_neg_mean_squared_error"])
        mae_folds = -scores["test_neg_mean_absolute_error"]
        r2_folds = scores["test_r2"]
        rows.append({
            "model": name,
            "rmse_mean": rmse_folds.mean(),
            "rmse_std": rmse_folds.std(),
            "mae_mean": mae_folds.mean(),
            "r2_mean": r2_folds.mean(),
            "r2_std": r2_folds.std(),
        })
        for fold_idx in range(cv):
            fold_rows.append({
                "model": name,
                "fold": fold_idx + 1,
                "rmse": rmse_folds[fold_idx],
                "mae": mae_folds[fold_idx],
                "r2": r2_folds[fold_idx],
            })
        print(f"  CV done: {name}  RMSE={rmse_folds.mean():.5f} ± {rmse_folds.std():.5f}")
    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def compute_learning_curves(
    models: dict,
    X: pd.DataFrame,
    y: pd.Series,
    n_points: int = 8,
) -> pd.DataFrame:
    """Train/test RMSE at increasing training sizes for each model."""
    train_sizes_frac = np.linspace(0.1, 1.0, n_points)
    rows = []
    for name, model in models.items():
        print(f"  Learning curve: {name}")
        train_sizes, train_scores, test_scores = learning_curve(
            model, X, y,
            train_sizes=train_sizes_frac,
            cv=3,
            scoring="neg_mean_squared_error",
            n_jobs=-1,
        )
        for i, size in enumerate(train_sizes):
            rows.append({
                "model": name,
                "train_size": int(size),
                "train_rmse": np.sqrt(-train_scores[i]).mean(),
                "test_rmse": np.sqrt(-test_scores[i]).mean(),
            })
    return pd.DataFrame(rows)


def write_portfolio_summary(
    df_model: pd.DataFrame,
    cleaning_counts: dict[str, int],
    results: pd.DataFrame,
    feature_importance: pd.DataFrame,
) -> None:
    best = results.sort_values("rmse").iloc[0]
    summary = f"""# Predicting Black Hole Mass from Quasar Spectra

## Project Snapshot

- **Goal:** Predict cataloged log black hole mass estimates for quasars using SDSS/VizieR spectral features.
- **Dataset:** VizieR quasar catalog loaded from `asu.tsv`.
- **Final modeling table:** {len(df_model):,} valid observations and 3 predictors.
- **Target:** `logMBHMgII-S11`, a Mg II-based log black hole mass estimate.
- **Predictors:** `logFWHM`, `logL`, and `z`.
- **Models compared:** Linear regression, polynomial ridge regression, and random forest regression.
- **Best model by RMSE:** {best["model"]} with RMSE {best["rmse"]:.4f}, MAE {best["mae"]:.4f}, and R² {best["r2"]:.4f}.

## Data Cleaning

| Step | Rows |
|---|---:|
| Raw rows loaded | {cleaning_counts["starting_rows"]:,} |
| Rows with numeric redshift | {cleaning_counts["numeric_redshift_rows"]:,} |
| Complete rows across selected fields | {cleaning_counts["complete_feature_rows"]:,} |
| Valid rows after physical filters | {cleaning_counts["valid_model_rows"]:,} |
| Removed rows | {cleaning_counts["removed_rows"]:,} |

## Model Results

{results.to_markdown(index=False, floatfmt=".6f")}

## Feature Importance

{feature_importance.to_markdown(index=False, floatfmt=".6f")}

## Portfolio Notes

The very strong scores should be interpreted carefully because the target is itself a cataloged virial mass estimate derived from physical quantities closely related to the predictors. In a portfolio presentation, this is best framed as a reproducible modeling and validation exercise rather than a claim of direct physical mass measurement.

Recommended visuals for the portfolio page:

- `eda_correlation_heatmap.png`
- `random_forest_actual_vs_predicted.png`
- `random_forest_residuals.png`
- `permutation_feature_importance.png`
"""
    (OUTPUT_DIR / "blackhole_project_summary.md").write_text(summary)


def main() -> None:
    df_model, cleaning_counts = load_and_clean_data()
    df_model.to_csv(PROJECT_DIR / "quasar_data.csv", index=False)
    df_model.head().to_csv(PROJECT_DIR / "quasar_summary.csv", index=False)

    plot_synthetic_spectrum()
    create_eda_plots(df_model)

    X = df_model[["logFWHM", "logL", "z"]]
    y = df_model["logMBHMgII-S11"]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    # Coefficient recovery — linear regression should rediscover the virial calibration
    lr_coef = LinearRegression().fit(X_train, y_train)
    print("Virial formula: log(M_BH) = 6.86 + 2.0*log(FWHM/1000) + 0.5*log(L/1e44)")
    print(f"  Learned logFWHM coef: {lr_coef.coef_[0]:.4f}  (known: 2.0000)")
    print(f"  Learned logL coef:    {lr_coef.coef_[1]:.4f}  (known: 0.5000)")
    print(f"  Learned z coef:       {lr_coef.coef_[2]:.6f}  (expected ~0)")
    coef_df = pd.DataFrame({
        "feature": ["logFWHM", "logL", "z", "intercept"],
        "learned": [lr_coef.coef_[0], lr_coef.coef_[1], lr_coef.coef_[2], lr_coef.intercept_],
        "known_virial": [2.0, 0.5, 0.0, float("nan")],
    })
    coef_df.to_csv(OUTPUT_DIR / "coefficient_recovery.csv", index=False)

    # Human-readable equation vs known virial formula
    learned_eq = (
        f"log(M_BH) = {lr_coef.intercept_:.4f}"
        f" + {lr_coef.coef_[0]:.4f}·logFWHM"
        f" + {lr_coef.coef_[1]:.4f}·logL"
        f" + {lr_coef.coef_[2]:.6f}·z"
    )
    known_eq = "log(M_BH) = 6.8600 + 2.0000·logFWHM + 0.5000·logL + 0.000000·z"
    pd.DataFrame({
        "equation_type": ["Learned by ML", "Known virial formula"],
        "equation": [learned_eq, known_eq],
        "intercept": [lr_coef.intercept_, 6.86],
        "logFWHM_coef": [lr_coef.coef_[0], 2.0],
        "logL_coef": [lr_coef.coef_[1], 0.5],
        "z_coef": [lr_coef.coef_[2], 0.0],
    }).to_csv(OUTPUT_DIR / "equation_recovery.csv", index=False)

    models = {
        "Linear Regression": LinearRegression(),
        "Lasso Regression": LassoCV(alphas=np.logspace(-4, 2, 30), cv=3, max_iter=10_000, n_jobs=-1),
        "Polynomial Ridge Regression": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("ridge", RidgeCV(alphas=np.logspace(-6, 6, 50))),
            ]
        ),
        "Random Forest Regression": RandomForestRegressor(
            n_estimators=200,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        results.append(evaluate_model(name, model, X_test, y_test))

        safe_name = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        plot_actual_vs_predicted(name, model, X_test, y_test, f"{safe_name}_actual_vs_predicted.png")
        plot_residuals(name, model, X_test, y_test, f"{safe_name}_residuals.png")

    results_df = pd.DataFrame(results).sort_values("rmse")
    results_df.to_csv(OUTPUT_DIR / "model_results.csv", index=False)

    # Predictions export — actual vs predicted for all models with subgroup labels
    pred_df = X_test.copy()
    pred_df["actual"] = y_test.values
    for name, model in models.items():
        safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        pred_df[f"pred_{safe}"] = model.predict(X_test)
        pred_df[f"resid_{safe}"] = pred_df["actual"] - pred_df[f"pred_{safe}"]
    pred_df["z_bin"] = pd.cut(
        pred_df["z"], bins=5,
        labels=["very_low_z", "low_z", "mid_z", "high_z", "very_high_z"],
    )
    pred_df["mass_quartile"] = pd.qcut(pred_df["actual"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
    pred_df.to_csv(OUTPUT_DIR / "predictions.csv", index=False)

    # 5-fold cross-validation (RF uses max_samples for speed)
    cv_models = {
        "Linear Regression": LinearRegression(),
        "Lasso Regression": LassoCV(alphas=np.logspace(-4, 2, 30), cv=3, max_iter=10_000, n_jobs=-1),
        "Polynomial Ridge Regression": Pipeline(
            steps=[
                ("scale", StandardScaler()),
                ("poly", PolynomialFeatures(degree=2, include_bias=False)),
                ("ridge", RidgeCV(alphas=np.logspace(-6, 6, 50))),
            ]
        ),
        "Random Forest Regression": RandomForestRegressor(
            n_estimators=50, max_samples=50_000,
            min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }
    print("\nRunning 5-fold cross-validation...")
    cv_df, cv_fold_df = run_cross_validation(cv_models, X, y)
    cv_df.to_csv(OUTPUT_DIR / "cv_results.csv", index=False)
    cv_fold_df.to_csv(OUTPUT_DIR / "cv_fold_scores.csv", index=False)

    print("\nComputing learning curves...")
    # Learning curve RF uses max_samples=None so small training folds don't fail.
    # (max_samples=50_000 causes ValueError when a fold has fewer than 50k rows.)
    lc_models = {
        **{k: v for k, v in cv_models.items() if k != "Random Forest Regression"},
        "Random Forest Regression": RandomForestRegressor(
            n_estimators=50, max_samples=None,
            min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1,
        ),
    }
    lc_df = compute_learning_curves(lc_models, X, y)
    lc_df.to_csv(OUTPUT_DIR / "learning_curves.csv", index=False)

    rf = models["Random Forest Regression"]
    permutation = permutation_importance(
        rf,
        X_test,
        y_test,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="r2",
        n_jobs=-1,
    )
    importance_df = pd.DataFrame(
        {
            "feature": X.columns,
            "importance": permutation.importances_mean,
            "std": permutation.importances_std,
        }
    ).sort_values("importance", ascending=False)
    importance_df.to_csv(OUTPUT_DIR / "permutation_feature_importance.csv", index=False)

    plt.figure(figsize=(6, 4))
    plt.barh(importance_df["feature"], importance_df["importance"], xerr=importance_df["std"])
    plt.xlabel("Decrease in R² after permutation")
    plt.title("Permutation Feature Importance")
    plt.gca().invert_yaxis()
    savefig("permutation_feature_importance.png")

    write_portfolio_summary(df_model, cleaning_counts, results_df, importance_df)

    print("\nCleaning summary:")
    for key, value in cleaning_counts.items():
        print(f"  {key}: {value:,}")
    print("\nTest-set model results:")
    print(results_df.to_string(index=False))
    print("\n5-fold CV results:")
    print(cv_df.to_string(index=False))
    print(f"\nSaved portfolio artifacts to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
