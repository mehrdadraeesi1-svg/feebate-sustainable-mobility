"""
plotting.py — Unified, publication-quality plotting for the framework
=====================================================================
Generates, per cycle, the Pareto front with marked strategic points and the
hypervolume convergence curve; and, across cycles, a combined Pareto overlay
and the Fiscal Information Gap bar chart. Saves PNG (300 dpi) + optional
EPS/SVG. Style is consistent with the rest of the paper.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

from policy_analysis import strategic_points

_POINT_STYLE = {
    "Maximum_Sustainability": ("Max Sustainability", "#009E73", "o"),
    "Optimal_Compromise":     ("Optimal Compromise", "#E69F00", "D"),
    "Maximum_Profit":         ("Max Profit",          "#D55E00", "s"),
}


def _setup():
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except Exception:
        plt.style.use("seaborn-whitegrid")
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.labelsize": 14, "axes.titlesize": 15, "xtick.labelsize": 12,
        "ytick.labelsize": 12, "legend.fontsize": 11, "figure.dpi": 300,
    })


def _save(fig, path, out):
    fig.savefig(path + ".png", dpi=out.dpi, bbox_inches="tight")
    if out.save_vector:
        for ext in ("eps", "svg"):
            try:
                fig.savefig(f"{path}.{ext}", bbox_inches="tight")
            except Exception:
                pass
    plt.close(fig)


def plot_cycle(result, out, cycle_dir):
    _setup()
    sci, cost = result.sci, result.cost
    pts = strategic_points(result)

    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    # Pareto
    ax[0].scatter(sci, cost / 1e6, s=45, facecolors="none",
                  edgecolors="royalblue", linewidth=1.3, label="Pareto solutions")
    for key, (lbl, col, mk) in _POINT_STYLE.items():
        p = pts[key]
        ax[0].scatter(p["SCI"], p["net_cost_usd"] / 1e6, c=col, marker=mk,
                      s=110, edgecolors="black", zorder=5, label=lbl)
    ax[0].axhline(0, color="k", ls="--", lw=0.8)
    ax[0].set_xlabel("Average SCI in Target Year (higher better)")
    ax[0].set_ylabel("Net Cost to Government [M USD] (lower better)")
    ax[0].set_title(f"Pareto Front — {result.cycle} "
                    f"(pop, {result.n_pareto} pts)")
    ax[0].legend(fontsize=9)
    ax[0].grid(True, ls="--", lw=0.4)

    # HV convergence
    if len(result.hv_trajectory):
        ax[1].plot(range(1, len(result.hv_trajectory) + 1), result.hv_trajectory,
                   "-o", ms=3, color="darkred")
        ax[1].set_xlabel("Generation")
        ax[1].set_ylabel("Normalized Hypervolume")
        ax[1].set_title(f"HV Convergence — {result.cycle}")
        ax[1].grid(True, ls="--", lw=0.4)
    plt.tight_layout()
    _save(fig, os.path.join(cycle_dir, f"pareto_hv_{result.cycle}"), out)


def plot_combined_fronts(results, out, base_dir):
    _setup()
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for cyc, res in results.items():
        col = out.palette.get(cyc, None)
        ax.scatter(res.sci, res.cost / 1e6, s=35, alpha=0.8, label=cyc,
                   edgecolors=col, facecolors="none", linewidth=1.3)
    ax.axhline(0, color="k", ls="--", lw=0.8)
    ax.set_xlabel("Average SCI in Target Year (higher better)")
    ax.set_ylabel("Net Cost to Government [M USD] (lower better)")
    ax.set_title("Pareto Fronts Across Driving Cycles")
    ax.legend(title="Driving Cycle")
    ax.grid(True, ls="--", lw=0.4)
    plt.tight_layout()
    _save(fig, os.path.join(base_dir, "pareto_fronts_all_cycles"), out)


def plot_fiscal_gap(gap_df, out, base_dir):
    _setup()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    colors = [out.palette.get(c, "#555") for c in gap_df["cycle"]]
    ax.bar(gap_df["cycle"], gap_df["net_cost_usd"] / 1e6, color=colors,
           edgecolor="black", zorder=3)
    ax.axhline(0, color="k", lw=1)
    ax.set_ylabel("Net Cost to Government [M USD]")
    ax.set_title("Fiscal Outcome by Evaluation Cycle (Max-Sustainability point)")
    ax.grid(axis="y", ls="--", lw=0.4, zorder=0)
    for i, v in enumerate(gap_df["net_cost_usd"] / 1e6):
        ax.text(i, v + (0.01 if v >= 0 else -0.03), f"${v:.2f}M",
                ha="center", va="bottom" if v >= 0 else "top", fontsize=10)
    plt.tight_layout()
    _save(fig, os.path.join(base_dir, "fiscal_information_gap"), out)
