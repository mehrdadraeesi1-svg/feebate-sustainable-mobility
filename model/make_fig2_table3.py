"""R3 Figure 2 (MPGe) and Table 3 (% change vs WLTC) from the final vehicle inventories.

MPGe = K / FC, with K the per-technology conversion constant recovered from the R2
AMESim gasoline-gallon-equivalent exports (figures_v3/data/mpge_r2_basis.csv), so the
energy-equivalence basis is unchanged from R2; only the fuel consumption changes.
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures_v3"; OUT.mkdir(exist_ok=True)
FILES = {"WLTC": "vehicle_WLTC - sci.csv", "TDC-1": "vehicle_TDC-1 -sci.csv",
         "TDC-2": "vehicle_TDC-2 -sci.csv", "TDC-3": "vehicle_TDC-3 - sci.csv"}
CYCLE_ORDER = ["TDC-1", "TDC-2", "TDC-3", "WLTC"]
CYCLE_COLORS = {"TDC-1": "#0072B2", "TDC-2": "#E69F00", "TDC-3": "#009E73", "WLTC": "#D55E00"}
TECH_ORDER = ["CNG", "Gasoline", "LPG", "CNG HEV", "Gasoline HEV", "EV", "FCHEV"]


def main():
    K = pd.read_csv(OUT / "data" / "mpge_r2_basis.csv").groupby("tech").K.mean()
    rows = []
    for c, f in FILES.items():
        d = pd.read_csv(HERE / f)
        for _, r in d.iterrows():
            rows.append(dict(cycle=c, tech=r["name"], fc=r["initial_fuel_consumption"],
                             mpge=K[r["name"]] / r["initial_fuel_consumption"]))
    df = pd.DataFrame(rows)
    piv = df.pivot(index="tech", columns="cycle", values="mpge").reindex(index=TECH_ORDER, columns=CYCLE_ORDER)
    piv.round(2).to_csv(OUT / "Fig2_MPGe_values.csv")
    t3 = pd.DataFrame({f"{c} vs WLTC (%)": (piv[c] / piv["WLTC"] - 1) * 100 for c in ["TDC-1", "TDC-2", "TDC-3"]})
    t3.round(1).to_csv(OUT / "Table3_MPGe_vs_WLTC.csv")

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "axes.labelsize": 15, "xtick.labelsize": 12.5, "ytick.labelsize": 12.5,
                         "legend.fontsize": 12, "legend.title_fontsize": 12.5})
    fig, ax = plt.subplots(figsize=(13, 6.6))
    x = np.arange(len(TECH_ORDER)); w = 0.8 / 4
    for i, c in enumerate(CYCLE_ORDER):
        b = ax.bar(x + (i - 1.5) * w, piv[c].values, w, label=c, color=CYCLE_COLORS[c],
                   edgecolor="black", linewidth=0.6, zorder=3)
        ax.bar_label(b, fmt="%.1f", padding=2, fontsize=9, rotation=90)
    ax.set_xticks(x); ax.set_xticklabels(TECH_ORDER, rotation=15, ha="right")
    ax.set_xlabel("Vehicle technology"); ax.set_ylabel("Overall fuel economy (MPG / MPGe)")
    ax.grid(axis="y", linestyle="--", alpha=0.5, zorder=0)
    ax.set_ylim(0, np.nanmax(piv.values) * 1.2)
    ax.legend(title="Driving cycle", ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("png", "eps", "svg", "pdf"):
        fig.savefig(OUT / f"Fig2_MPGe.{ext}", dpi=300, bbox_inches="tight")
    print(piv.round(1).to_string()); print(t3.round(1).to_string())


if __name__ == "__main__":
    main()
