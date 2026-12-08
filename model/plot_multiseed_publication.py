"""Publication figures for the corrected five-seed NSGA-II results."""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import t as student_t


HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "multiseed_results_lca_corrected"
OUT = HERE.parent / "figures_lca_corrected"
OUT.mkdir(parents=True, exist_ok=True)

CYCLES = ["WLTC", "TDC-1", "TDC-2", "TDC-3"]
COLORS = {
    "WLTC": "#0072B2", "TDC-1": "#D55E00",
    "TDC-2": "#009E73", "TDC-3": "#CC79A7",
}


def setup():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.linewidth": 0.8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
    })


def save(fig, stem):
    for ext in ("png", "pdf", "svg", "eps"):
        fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)


def pareto_figure():
    setup()
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.8), constrained_layout=True)
    for label, cycle, ax in zip("abcd", CYCLES, axes.flat):
        pooled = pd.read_csv(DATA / f"{cycle}_pooled_pareto.csv").sort_values("SCI")
        ax.plot(
            pooled["SCI"], pooled["net_cost_usd"] / 1e9,
            color=COLORS[cycle], lw=1.2, alpha=0.9,
            label=f"Pooled front (n={len(pooled)})",
        )
        ax.scatter(
            pooled["SCI"], pooled["net_cost_usd"] / 1e9,
            s=5, facecolors="none", edgecolors=COLORS[cycle],
            linewidths=0.35, alpha=0.45,
        )
        points = pd.read_csv(DATA / f"{cycle}_pooled_strategic_points.csv")
        styles = {
            "Maximum_Sustainability": ("o", "Max sustainability"),
            "Optimal_Compromise": ("D", "Compromise"),
            "Maximum_Profit": ("s", "Max fiscal saving"),
        }
        for row in points.itertuples(index=False):
            marker, name = styles[row.point]
            ax.errorbar(
                row.SCI, row.net_cost_usd / 1e9,
                fmt=marker, ms=5.0, mfc="white", mec="black",
                label=name, zorder=5,
            )
        ax.axhline(0, color="0.25", ls="--", lw=0.7)
        ax.set_title(f"({label}) {cycle}", loc="left", fontweight="bold")
        ax.set_xlabel("Fleet-weighted SCI")
        ax.set_ylabel("Net government cost (billion USD)")
        ax.grid(True, ls=":", lw=0.45, color="0.8")
        if label == "a":
            ax.legend(frameon=False, loc="best")
    save(fig, "Fig9_corrected_multiseed_pareto")


def hypervolume_figure():
    setup()
    data = pd.read_csv(DATA / "all_hv_trajectories.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    critical = student_t.ppf(0.975, 4)
    for label, cycle, ax in zip("abcd", CYCLES, axes.flat):
        part = data[data["cycle"] == cycle]
        for _, seed_data in part.groupby("seed"):
            ax.plot(
                seed_data["generation"], seed_data["hypervolume"],
                color=COLORS[cycle], alpha=0.20, lw=0.65,
            )
        summary = part.groupby("generation")["hypervolume"].agg(["mean", "std", "count"])
        half = critical * summary["std"] / np.sqrt(summary["count"])
        x = summary.index.to_numpy(dtype=float)
        mean = summary["mean"].to_numpy(dtype=float)
        half = half.to_numpy(dtype=float)
        ax.fill_between(x, mean - half, mean + half, color=COLORS[cycle], alpha=0.16)
        ax.plot(x, mean, color=COLORS[cycle], lw=1.5, label="Mean (95% t-CI)")
        ax.axvspan(120, 150, color="0.8", alpha=0.18, lw=0)
        ax.set_title(f"({label}) {cycle}", loc="left", fontweight="bold")
        ax.set_xlabel("Generation")
        ax.set_ylabel("Normalized hypervolume")
        ax.grid(True, ls=":", lw=0.45, color="0.8")
        if label == "a":
            ax.legend(frameon=False, loc="lower right")
    save(fig, "Fig10_corrected_hv_trajectories")


def fiscal_gap_figure():
    setup()
    gap = pd.read_csv(DATA / "fiscal_information_gap_ci95.csv")
    gap = gap[gap["cycle"] != "WLTC"].set_index("cycle").loc[CYCLES[1:]].reset_index()
    values = gap["gap_mean_usd"].to_numpy() / 1e9
    errors = gap["gap_ci95_halfwidth_usd"].to_numpy() / 1e9
    fig, ax = plt.subplots(figsize=(5.6, 3.8), constrained_layout=True)
    bars = ax.bar(
        gap["cycle"], values, yerr=errors, capsize=4,
        color=[COLORS[c] for c in gap["cycle"]], edgecolor="black",
        linewidth=0.7,
    )
    ax.axhline(0, color="black", lw=0.8)
    ax.set_ylabel("Fiscal Information Gap vs WLTC (billion USD)")
    ax.set_xlabel("Local driving cycle")
    ax.grid(axis="y", ls=":", lw=0.45, color="0.8")
    for bar, value, error in zip(bars, values, errors):
        offset = 0.35 if value >= 0 else -0.35
        ax.text(
            bar.get_x() + bar.get_width() / 2, value + offset,
            f"{value:+.{4 if error < 0.01 else 2}f} ± {error:.{4 if error < 0.01 else 2}f}", ha="center",
            va="bottom" if value >= 0 else "top", fontsize=8,
        )
    save(fig, "Fig11_corrected_fiscal_information_gap")


if __name__ == "__main__":
    pareto_figure()
    hypervolume_figure()
    fiscal_gap_figure()
    print(f"Figures written to {OUT}")
