"""Publication-ready corrected one-way sensitivity figure."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "sensitivity_results_lca_corrected" / "sensitivity_results.csv"
OUT = HERE.parent / "figures_lca_corrected"

LABELS = {
    "discount_rate": "Discount rate",
    "beta_sci": "SCI steepness (β)",
    "lambda_logit": "Logit concentration (λ)",
    "social_cost_co2": "Social cost of CO₂",
    "grid_greening": "Grid renewable share",
    "fuel_subsidy_reform": "Fossil-fuel price multiplier",
    "fleet_inertia": "Fleet inertia",
}
BASE_VALUES = {
    "discount_rate": 0.06, "beta_sci": 5, "lambda_logit": 15,
    "social_cost_co2": 20, "grid_greening": 0.081,
    "fuel_subsidy_reform": 1.0, "fleet_inertia": 0.90,
}


def main():
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
        "figure.dpi": 150, "savefig.dpi": 600,
    })
    df = pd.read_csv(DATA)
    rows = []
    for analysis, group in df.groupby("analysis", sort=False):
        base_value = BASE_VALUES[analysis]
        base = group.iloc[(group["value"] - base_value).abs().argsort()[:1]].iloc[0]
        rows.append({
            "analysis": analysis,
            "label": LABELS[analysis],
            "sci_lo": group["SCI_2039"].min() - base["SCI_2039"],
            "sci_hi": group["SCI_2039"].max() - base["SCI_2039"],
            "cost_lo": (group["net_cost_usd"].min() - base["net_cost_usd"]) / 1e9,
            "cost_hi": (group["net_cost_usd"].max() - base["net_cost_usd"]) / 1e9,
            "span": group["SCI_2039"].max() - group["SCI_2039"].min(),
        })
    plot = pd.DataFrame(rows).sort_values("span", ascending=True).reset_index(drop=True)
    y = range(len(plot))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True)
    colors = ("#3B7EA1", "#D95F02")
    for ax, lo_col, hi_col, xlabel, title in [
        (axes[0], "sci_lo", "sci_hi", "Change from baseline SCI", "(a) Fleet-weighted SCI in 2039"),
        (axes[1], "cost_lo", "cost_hi", "Change from baseline net cost (billion USD)", "(b) Cumulative fiscal outcome"),
    ]:
        lo = plot[lo_col]
        hi = plot[hi_col]
        ax.barh(y, -lo, left=lo, color=colors[0], edgecolor="black", linewidth=0.5, label="Lower bound")
        ax.barh(y, hi, left=0, color=colors[1], edgecolor="black", linewidth=0.5, label="Upper bound")
        ax.axvline(0, color="black", lw=0.8)
        ax.grid(axis="x", linestyle=":", alpha=0.5)
        ax.set_xlabel(xlabel)
        ax.set_title(title, loc="left", fontweight="bold")
    axes[0].set_yticks(list(y), plot["label"])
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "Fig11_corrected_oneway_sensitivity"
    for ext in ("png", "pdf", "svg", "eps"):
        fig.savefig(stem.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(stem)


if __name__ == "__main__":
    main()
