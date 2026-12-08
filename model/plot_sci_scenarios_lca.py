"""Generate Figure 8 directly from the corrected vehicle-cycle inputs."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fleet_simulation import simulate_fleet_evolution_with_dual_feebate


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures_lca_corrected"
DATA_OUT = HERE.parent / "scenario_results_lca_corrected" / "vehicle_sci_2039.csv"
CYCLES = {
    "WLTC": "vehicle_WLTC - sci.csv",
    "TDC-1": "vehicle_TDC-1 -sci.csv",
    "TDC-2": "vehicle_TDC-2 -sci.csv",
    "TDC-3": "vehicle_TDC-3 - sci.csv",
}
SCENARIOS = {
    "Balanced": (0.4, 0.4, 0.2),
    "Economy-Focused": (0.7, 0.2, 0.1),
    "Environment-Focused": (0.2, 0.7, 0.1),
}
POLICY = dict(
    initial_subsidy_pivot=8000.7, fuel_subsidy_pivot=0.8,
    penalty_rate=0.8, annual_new_vehicles=100000,
    start_year=2025, end_year=2039, feebate_mode="base",
)
MODELS = ["ICE", "ICE_CNG", "HEV", "HEV_CNG", "EV", "FCHEV", "LPG"]
LABELS = ["Gasoline", "CNG", "Gasoline\nHEV", "CNG HEV", "EV", "FCHEV", "LPG"]
COLORS = {"WLTC": "#0072B2", "TDC-1": "#D55E00",
          "TDC-2": "#009E73", "TDC-3": "#CC79A7"}


def calculate():
    rows = []
    for scenario, weights in SCENARIOS.items():
        for cycle, filename in CYCLES.items():
            vehicles = pd.read_csv(HERE / filename)
            _, fleet, *_ = simulate_fleet_evolution_with_dual_feebate(
                vehicles, sci_weights=weights, **POLICY
            )
            final = fleet[fleet["year"] == 2039]
            for row in final.itertuples(index=False):
                rows.append({"scenario": scenario, "cycle": cycle,
                             "model": row.model, "SCI": row.SCI})
    return pd.DataFrame(rows)


def main():
    result = calculate()
    DATA_OUT.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(DATA_OUT, index=False)
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 7.5, "figure.dpi": 300, "savefig.dpi": 300,
    })
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 7.6), sharex=True,
                             constrained_layout=True)
    x = np.arange(len(MODELS))
    width = 0.19
    for panel, (scenario, ax) in enumerate(zip(SCENARIOS, axes)):
        subset = result[result["scenario"] == scenario]
        for offset, cycle in enumerate(CYCLES):
            values = subset[subset["cycle"] == cycle].set_index("model").loc[MODELS, "SCI"]
            ax.bar(x + (offset - 1.5) * width, values, width,
                   label=cycle, color=COLORS[cycle], edgecolor="black", linewidth=0.35)
        ax.set_ylim(0, 1.02)
        ax.set_ylabel("SCI")
        ax.set_title(f"({chr(97 + panel)}) {scenario}", loc="left", fontweight="bold")
        ax.grid(axis="y", linestyle=":", linewidth=0.45, color="0.8")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(ncol=4, frameon=False, loc="upper center")
    axes[-1].set_xticks(x, LABELS)
    axes[-1].set_xlabel("Vehicle technology")
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf", "svg", "eps"):
        fig.savefig(OUT / f"Fig8_corrected_SCI_scenarios.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(result.groupby(["scenario", "cycle"])["SCI"].agg(["min", "max"]).to_string())


if __name__ == "__main__":
    main()
