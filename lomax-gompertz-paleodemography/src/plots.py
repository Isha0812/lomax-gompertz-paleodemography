"""
Generate diagnostic plots for the Lomax-Gompertz paleodemography analysis:
  1. Empirical (Kaplan-Meier / Nelson-Aalen style) vs fitted hazard curves
  2. PP and QQ plots for the Lomax-Gompertz fit
  3. AIC/BIC model comparison bar chart
  4. Bathtub hazard illustration directly from the published life table m(x)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from distributions import (
    lomax_hazard, gompertz_hazard, lg_hazard, lg_survival,
    fit_lomax, fit_gompertz, fit_lomax_gompertz,
)

plt.rcParams["figure.dpi"] = 140
plt.rcParams["font.size"] = 10

COLORS = {
    "empirical": "#444444",
    "lomax": "#4C72B0",
    "gompertz": "#DD8452",
    "lg": "#55A868",
}


def empirical_hazard_from_life_table(lt: pd.DataFrame):
    """Use the published m(x) (central death rate) as the empirical hazard,
    plotted at the midpoint of each age interval."""
    lt = lt.sort_values("Age").reset_index(drop=True)
    age_start = lt["Age"].values.astype(float)
    age_int = lt["AgeInt"].values.astype(float)
    age_int_capped = np.where(age_int >= 99, 10.0, age_int)
    midpoints = age_start + age_int_capped / 2.0
    mx = lt["m(x)"].values.astype(float)
    return midpoints, mx


def plot_hazard_comparison(lt, fits, sex, outpath):
    mid, mx = empirical_hazard_from_life_table(lt)
    x = np.linspace(0.01, 95, 400)

    a, b = fits["lomax"].x
    c, d = fits["gompertz"].x
    a2, b2, c2, d2 = fits["lomax_gompertz"].x

    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.scatter(mid, mx, color=COLORS["empirical"], s=28, zorder=5,
               label="Empirical m(x), published life table")
    ax.plot(x, lomax_hazard(x, a, b), color=COLORS["lomax"], lw=2,
            ls="--", label=f"Lomax only (AIC penalised, poor fit)")
    ax.plot(x, gompertz_hazard(x, c, d), color=COLORS["gompertz"], lw=2,
            ls="--", label="Gompertz only")
    ax.plot(x, lg_hazard(x, a2, b2, c2, d2), color=COLORS["lg"], lw=2.5,
            label="Lomax-Gompertz (compound)")

    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Hazard rate")
    ax.set_title(f"Bathtub-shaped mortality hazard — Sweden {sex}, 1751–1790")
    ax.set_ylim(0, max(mx) * 1.15)
    ax.legend(frameon=False, fontsize=8.5, loc="upper center")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_pp_qq(t, event, fit_params, sex, outpath):
    a, b, c, d = fit_params
    t_sorted = np.sort(t)
    n = len(t_sorted)

    # Theoretical CDF under fitted Lomax-Gompertz
    F_theory = 1 - lg_survival(t_sorted, a, b, c, d)
    # Empirical CDF
    F_emp = (np.arange(1, n + 1) - 0.5) / n

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))

    # PP plot
    axes[0].scatter(F_emp, F_theory, s=8, color=COLORS["lg"], alpha=0.5)
    axes[0].plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    axes[0].set_xlabel("Empirical probability")
    axes[0].set_ylabel("Theoretical probability (Lomax-Gompertz)")
    axes[0].set_title(f"PP plot — {sex}")
    axes[0].spines[["top", "right"]].set_visible(False)

    # QQ plot: invert F_theory numerically via the survival function on a grid
    grid = np.linspace(0.001, 99.9, 4000)
    S_grid = lg_survival(grid, a, b, c, d)
    F_grid = 1 - S_grid
    quantile_theory = np.interp(F_emp, F_grid, grid)

    axes[1].scatter(quantile_theory, t_sorted, s=8, color=COLORS["lg"], alpha=0.5)
    lims = [0, max(t_sorted.max(), quantile_theory.max())]
    axes[1].plot(lims, lims, color="grey", lw=1, ls="--")
    axes[1].set_xlabel("Theoretical quantile (Lomax-Gompertz)")
    axes[1].set_ylabel("Empirical quantile (age at death)")
    axes[1].set_title(f"QQ plot — {sex}")
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


def plot_aic_comparison(results_df, outpath):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    models = ["Lomax", "Gompertz", "Lomax-Gompertz"]
    colors = [COLORS["lomax"], COLORS["gompertz"], COLORS["lg"]]
    width = 0.35

    for i, sex in enumerate(["male", "female"]):
        sub = results_df[results_df["population"] == sex].set_index("model").loc[models]
        x = np.arange(len(models)) + (i - 0.5) * width
        ax.bar(x, sub["aic"], width=width, color=colors,
               alpha=0.55 if sex == "female" else 1.0,
               edgecolor="black", linewidth=0.6,
               label=sex.capitalize(), hatch="//" if sex == "female" else None)

    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels(models)
    ax.set_ylabel("AIC (lower = better fit)")
    ax.set_title("Model comparison: AIC by sex")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(outpath, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    df = pd.read_csv("../data/simulated_lifetimes_sweden_1751_1790.csv")
    results = pd.read_csv("../results/model_comparison.csv")
    results["params"] = results["params"].apply(eval)

    for sex in ["male", "female"]:
        lt = pd.read_csv(f"../data/sweden_1751_1790_{sex}.csv")
        sub = df[df["sex"] == sex]
        t = sub["age_at_death"].values
        event = sub["event"].values

        res_l = fit_lomax(t, event)
        res_g = fit_gompertz(t, event)
        res_lg = fit_lomax_gompertz(t, event)
        fits = {"lomax": res_l, "gompertz": res_g, "lomax_gompertz": res_lg}

        plot_hazard_comparison(lt, fits, sex, f"../results/hazard_comparison_{sex}.png")
        plot_pp_qq(t, event, res_lg.x, sex, f"../results/pp_qq_{sex}.png")
        print(f"Saved plots for {sex}")

    plot_aic_comparison(results, "../results/aic_comparison.png")
    print("Saved AIC comparison plot")
