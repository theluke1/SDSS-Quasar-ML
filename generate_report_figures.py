"""
Generate publication-quality figures for the Quasar Black Hole Mass ML Report.
Outputs all figures to report_figures/ as PDFs.
Run once before compiling the LaTeX document.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

# ── Paths ─────────────────────────────────────────────────────────────────────
PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "quasar_data.csv"
FIG_DIR = PROJECT_DIR / "report_figures"
FIG_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.2

# ── Style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "legend.framealpha": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

MODEL_COLORS = {
    "Linear Regression": "#2166ac",
    "Lasso": "#d62728",
    "Polynomial Ridge": "#2ca02c",
    "Random Forest": "#ff7f0e",
}


def save(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close("all")
    print(f"  saved {name}.pdf")


# ── Figure 1: Stylized Quasar Spectrum ────────────────────────────────────────
def fig_spectrum() -> None:
    def gaussian(x, center, fwhm, height):
        sigma = fwhm / (2 * np.sqrt(2 * np.log(2)))
        return height * np.exp(-0.5 * ((x - center) / sigma) ** 2)

    wl = np.linspace(2000, 5000, 4000)
    continuum = (wl / 3000) ** -1.5
    continuum /= continuum.max()
    spec = continuum + gaussian(wl, 2798, 80, 0.55) + gaussian(wl, 4861, 40, 0.14)

    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(wl, spec, color="#2166ac", lw=1.4, label="Quasar flux (modeled)")
    ax.fill_between(wl, 0, spec, alpha=0.08, color="#2166ac")
    ax.axvline(2798, color="#d62728", lw=1.6, ls="--")

    # FWHM arrow
    peak_y = spec[np.argmin(np.abs(wl - 2798))]
    half_max = (peak_y + continuum[np.argmin(np.abs(wl - 2798))]) / 2
    ax.annotate(
        "",
        xy=(2798 - 37, half_max),
        xytext=(2798 + 37, half_max),
        arrowprops=dict(arrowstyle="<->", color="#444444", lw=1.3),
    )
    ax.text(2798, half_max + 0.025, "FWHM", ha="center", va="bottom",
            fontsize=9, color="#444444")
    ax.annotate(
        r"Mg\,{\sc ii} $\lambda$2798",
        xy=(2798, 1.36),
        xytext=(3200, 1.32),
        arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2),
        color="#d62728", fontsize=9.5, va="top",
    )
    ax.set_xlabel(r"Rest-frame wavelength (\AA)")
    ax.set_ylabel("Normalised flux")
    ax.set_title("Stylized Quasar UV Spectrum — Mg\\ II Emission Line")
    ax.set_xlim(2000, 5000)
    ax.set_ylim(0, 1.55)
    ax.legend(loc="upper right")
    save("fig1_spectrum")


# ── Load data and train models ────────────────────────────────────────────────
def load_and_train():
    print("Loading data...")
    df = pd.read_csv(DATA_PATH)
    X = df[["logFWHM", "logL", "z"]]
    y = df["logMBHMgII-S11"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Lasso": LassoCV(alphas=np.logspace(-4, 2, 20), cv=3, max_iter=5000, n_jobs=-1),
        "Polynomial Ridge": Pipeline([
            ("scale", StandardScaler()),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("ridge", RidgeCV(alphas=np.logspace(-4, 4, 30))),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=80, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
        ),
    }

    print("Training models (RF may take ~30 s)...")
    for name, m in models.items():
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        rmse = np.sqrt(mean_squared_error(y_te, pred))
        r2 = r2_score(y_te, pred)
        print(f"  {name}: RMSE={rmse:.5f}, R2={r2:.6f}")

    return models, X_tr, X_te, y_tr, y_te, df


# ── Figure 2: EDA Panel ───────────────────────────────────────────────────────
def fig_eda(df: pd.DataFrame) -> None:
    sample = df.sample(25_000, random_state=RANDOM_STATE)
    fig, axes = plt.subplots(2, 2, figsize=(9, 7))

    # (a) Mass distribution
    axes[0, 0].hist(df["logMBHMgII-S11"], bins=55, color="#2166ac",
                    alpha=0.85, edgecolor="white", lw=0.3)
    axes[0, 0].set_xlabel(r"$\log(M_{\rm BH}/M_\odot)$")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("(a) Black Hole Mass Distribution")

    # (b) logFWHM vs log(M_BH)
    axes[0, 1].scatter(sample["logFWHM"], sample["logMBHMgII-S11"],
                       alpha=0.18, s=4, color="#d62728", rasterized=True)
    axes[0, 1].set_xlabel(r"$\log_{10}(\mathrm{FWHM}_{\rm Mg\,II}\;[\mathrm{km\,s}^{-1}])$")
    axes[0, 1].set_ylabel(r"$\log(M_{\rm BH}/M_\odot)$")
    axes[0, 1].set_title("(b) Emission Line Width vs. Mass")

    # (c) logL vs log(M_BH)
    axes[1, 0].scatter(sample["logL"], sample["logMBHMgII-S11"],
                       alpha=0.18, s=4, color="#2ca02c", rasterized=True)
    axes[1, 0].set_xlabel(r"$\log_{10}(L_{3000}\;[\mathrm{erg\,s}^{-1}])$")
    axes[1, 0].set_ylabel(r"$\log(M_{\rm BH}/M_\odot)$")
    axes[1, 0].set_title("(c) Continuum Luminosity vs. Mass")

    # (d) Correlation heatmap
    corr = df.corr(numeric_only=True)
    labels = [r"$\log$ FWHM", r"$\log L$", r"$z$", r"$\log M_{\rm BH}$"]
    im = axes[1, 1].imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    axes[1, 1].set_xticks(range(4), labels, rotation=30, ha="right", fontsize=8.5)
    axes[1, 1].set_yticks(range(4), labels, fontsize=8.5)
    for i in range(4):
        for j in range(4):
            val = corr.iloc[i, j]
            tc = "white" if abs(val) > 0.6 else "black"
            axes[1, 1].text(j, i, f"{val:.2f}", ha="center", va="center",
                            color=tc, fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.046, pad=0.04)
    axes[1, 1].set_title("(d) Feature Correlation Matrix")

    fig.suptitle("Exploratory Data Analysis — 366,000 SDSS Quasars", fontsize=12, y=1.01)
    save("fig2_eda")


# ── Figure 3: Coefficient Recovery ───────────────────────────────────────────
def fig_coeff_recovery(lr_model) -> None:
    features = [r"$\log$ FWHM", r"$\log L$", r"$z$"]
    learned = list(lr_model.coef_)
    known = [2.0, 0.5, 0.0]
    colors_l = ["#2166ac", "#2ca02c", "#d62728"]

    x = np.arange(len(features))
    width = 0.35

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    bars1 = ax.bar(x - width / 2, learned, width, label="Learned (OLS)",
                   color=colors_l, alpha=0.88, edgecolor="white")
    bars2 = ax.bar(x + width / 2, known, width, label="V\\&O 2009 reference",
                   color=colors_l, alpha=0.40, edgecolor="#444", linewidth=0.8,
                   hatch="///")

    for bar, val in zip(bars1, learned):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)
    for bar, val in zip(bars2, known):
        if val != 0.0:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.015,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=8.5)

    ax.set_xticks(x, features, fontsize=10)
    ax.set_ylabel("Coefficient value")
    ax.set_title("OLS Coefficient Recovery vs. Known Virial Formula")
    ax.legend()
    ax.set_ylim(-0.1, 2.6)
    ax.axhline(0, color="black", lw=0.7, alpha=0.5)
    save("fig3_coeff")


# ── Figure 4: Actual vs Predicted (2×2) ───────────────────────────────────────
def fig_actual_vs_pred(models: dict, X_te, y_te) -> None:
    names = list(models.keys())
    colors = list(MODEL_COLORS.values())
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    axes = axes.flatten()

    # sample test set for scatter (avoid huge PDFs)
    idx = np.random.RandomState(42).choice(len(y_te), size=min(15_000, len(y_te)), replace=False)
    y_samp = y_te.values[idx]

    for ax, name, color in zip(axes, names, colors):
        pred = models[name].predict(X_te)
        pred_samp = pred[idx]
        rmse = np.sqrt(mean_squared_error(y_te, pred))
        r2 = r2_score(y_te, pred)

        lo = min(y_samp.min(), pred_samp.min())
        hi = max(y_samp.max(), pred_samp.max())

        ax.scatter(y_samp, pred_samp, alpha=0.15, s=3, color=color, rasterized=True)
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.3, label="Perfect fit")
        ax.set_xlabel(r"Actual $\log(M_{\rm BH}/M_\odot)$")
        ax.set_ylabel(r"Predicted $\log(M_{\rm BH}/M_\odot)$")
        ax.set_title(name)
        ax.text(0.04, 0.95,
                f"RMSE = {rmse:.4g}\n$R^2$ = {r2:.6f}",
                transform=ax.transAxes, va="top", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    fig.suptitle("Actual vs.\ Predicted — All Models (Hold-Out Test Set)", fontsize=12)
    save("fig4_predictions")


# ── Figure 5: CV RMSE Comparison ─────────────────────────────────────────────
def fig_cv_comparison() -> None:
    # Hardcoded from cv_results.csv
    names = ["Linear\nRegression", "Lasso", "Polynomial\nRidge", "Random\nForest"]
    rmse_means = [1.791e-5, 8.111e-3, 2.167e-3, 2.255e-2]
    rmse_stds = [2.51e-8, 1.00e-4, 8.42e-4, 7.17e-3]
    colors = list(MODEL_COLORS.values())

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    x = np.arange(len(names))
    bars = ax.bar(x, rmse_means, yerr=rmse_stds, color=colors, alpha=0.85,
                  capsize=5, edgecolor="white", error_kw={"elinewidth": 1.4, "ecolor": "#333"})
    ax.set_xticks(x, names, fontsize=9.5)
    ax.set_ylabel("Cross-Validation RMSE (log $M_\\odot$)")
    ax.set_title("5-Fold Cross-Validation RMSE Comparison")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.0e}" if v < 1e-3 else f"{v:.3f}"))

    for bar, mean, std in zip(bars, rmse_means, rmse_stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                mean * 1.6, f"{mean:.2e}",
                ha="center", va="bottom", fontsize=7.5, rotation=0)

    ax.text(0.98, 0.97, "Error bars = ±1 std across folds",
            transform=ax.transAxes, ha="right", va="top", fontsize=8, color="#555")
    save("fig5_cv")


# ── Figure 6: Permutation Feature Importance ─────────────────────────────────
def fig_feature_importance(rf_model, X_te, y_te) -> None:
    print("  Computing permutation importance (~1 min)...")
    perm = permutation_importance(
        rf_model, X_te, y_te,
        n_repeats=15, random_state=RANDOM_STATE, scoring="r2", n_jobs=-1,
    )
    features = [r"$\log$ FWHM", r"$\log L$", r"$z$"]
    imp = perm.importances_mean
    std = perm.importances_std

    order = np.argsort(imp)[::-1]
    colors_fi = ["#2166ac", "#2ca02c", "#d62728"]

    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    y_pos = np.arange(len(features))
    ax.barh(y_pos, imp[order], xerr=std[order],
            color=[colors_fi[i] for i in order],
            alpha=0.88, capsize=4, edgecolor="white",
            error_kw={"elinewidth": 1.3})
    ax.set_yticks(y_pos, [features[i] for i in order], fontsize=11)
    ax.set_xlabel(r"Mean decrease in $R^2$ after permutation")
    ax.set_title("Permutation Feature Importance (Random Forest)")
    ax.invert_yaxis()

    for i, (pos, val, s) in enumerate(zip(y_pos, imp[order], std[order])):
        ax.text(val + s + 0.005, pos, f"{val:.4f}", va="center", fontsize=8.5)

    save("fig6_importance")


# ── Figure 7: Residual Analysis ───────────────────────────────────────────────
def fig_residuals(models: dict, X_te, y_te) -> None:
    lr_res = y_te.values - models["Linear Regression"].predict(X_te)
    rf_res = y_te.values - models["Random Forest"].predict(X_te)
    z_vals = X_te["z"].values

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))

    # (a) LR residual distribution
    axes[0].hist(lr_res, bins=70, color="#2166ac", alpha=0.85,
                 edgecolor="white", lw=0.2)
    axes[0].axvline(0, color="black", lw=1.1, ls="--")
    axes[0].set_xlabel(r"Residual ($\log M_\odot$)")
    axes[0].set_ylabel("Count")
    axes[0].set_title(f"(a) Linear Regression Residuals\nstd = {lr_res.std():.2e}")
    axes[0].ticklabel_format(axis="x", style="sci", scilimits=(0, 0))

    # (b) RF residual distribution
    axes[1].hist(rf_res, bins=70, color="#ff7f0e", alpha=0.85,
                 edgecolor="white", lw=0.2)
    axes[1].axvline(0, color="black", lw=1.1, ls="--")
    axes[1].set_xlabel(r"Residual ($\log M_\odot$)")
    axes[1].set_ylabel("Count")
    axes[1].set_title(f"(b) Random Forest Residuals\nstd = {rf_res.std():.4f}")

    # (c) RF residuals vs redshift
    idx = np.random.RandomState(42).choice(len(rf_res), size=15_000, replace=False)
    axes[2].scatter(z_vals[idx], rf_res[idx], alpha=0.12, s=3,
                    color="#ff7f0e", rasterized=True)
    axes[2].axhline(0, color="black", lw=1.1, ls="--")
    # trend line
    z_bins = np.linspace(z_vals.min(), z_vals.max(), 30)
    z_centers = 0.5 * (z_bins[:-1] + z_bins[1:])
    bin_means = [rf_res[(z_vals >= z_bins[i]) & (z_vals < z_bins[i+1])].mean()
                 for i in range(len(z_bins) - 1)]
    axes[2].plot(z_centers, bin_means, color="#d62728", lw=2, label="Binned mean")
    axes[2].set_xlabel("Redshift $z$")
    axes[2].set_ylabel(r"RF Residual ($\log M_\odot$)")
    axes[2].set_title("(c) RF Residuals vs. Redshift")
    axes[2].legend()

    fig.suptitle("Residual Analysis", fontsize=12)
    save("fig7_residuals")


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Generating report figures ===\n")

    print("Figure 1: Quasar spectrum")
    fig_spectrum()

    models, X_tr, X_te, y_tr, y_te, df = load_and_train()

    print("\nFigure 2: EDA panel")
    fig_eda(df)

    print("Figure 3: Coefficient recovery")
    fig_coeff_recovery(models["Linear Regression"])

    print("Figure 4: Actual vs predicted")
    fig_actual_vs_pred(models, X_te, y_te)

    print("Figure 5: CV comparison")
    fig_cv_comparison()

    print("Figure 6: Feature importance")
    fig_feature_importance(models["Random Forest"], X_te, y_te)

    print("Figure 7: Residual analysis")
    fig_residuals(models, X_te, y_te)

    print(f"\nAll figures saved to {FIG_DIR}/")
