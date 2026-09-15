"""Regenerate source-resolved grid sensitivity under the harmonized TCE."""

from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sensitivity import _run


HERE = Path(__file__).resolve().parent
INPUT_DATA = HERE.parent / "sensitivity_results_corrected" / "grid_sensitivity_corrected.csv"
OUT_DATA = HERE.parent / "sensitivity_results_lca_corrected" / "grid_sensitivity_corrected.csv"
OUT_FIG = HERE.parent / "figures_lca_corrected" / "Fig12_corrected_grid_sensitivity"


def main():
    source = pd.read_csv(INPUT_DATA)
    vehicles = pd.read_csv(HERE / "vehicle_TDC-2 -sci.csv")
    rows = []
    for row in source.itertuples(index=False):
        data = vehicles.copy()
        mask = data["fuel_type"] == "Electricity"
        for col, ratio in {
            "co2_emissions": row.co2_ratio,
            "pm25_emissions": row.pm25_ratio,
            "sox_emissions": row.sox_ratio,
            "nox_emissions": row.co2_ratio,
            "co_emissions": row.co2_ratio,
        }.items():
            data.loc[mask, col] *= ratio
        sci, net, shares, _ = _run(data)
        rows.append({
            "scenario": row.scenario, "renewable_share": row.renewable_share,
            "co2_ratio": row.co2_ratio, "pm25_ratio": row.pm25_ratio,
            "sox_ratio": row.sox_ratio, "SCI_2039": sci,
            "net_cost_usd": net, "ev_share": shares.get("EV", 0.0),
        })
    result = pd.DataFrame(rows)
    OUT_DATA.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_DATA, index=False)

    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
        "figure.dpi": 300, "savefig.dpi": 300,
    })
    x = 100 * result["renewable_share"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), constrained_layout=True)
    ax = axes[0]
    ax.plot(x, result["ev_share"], "o-", color="#0072B2", label="EV share")
    ax.set_xlabel("Renewable share in grid (%)")
    ax.set_ylabel("EV share in 2039 (%)", color="#0072B2")
    twin = ax.twinx()
    twin.plot(x, result["SCI_2039"], "s--", color="#D55E00", label="SCI")
    twin.set_ylabel("Fleet-weighted SCI", color="#D55E00")
    ax.set_title("(a) Fleet outcome", loc="left", fontweight="bold")
    for col, label, color in [
        ("co2_ratio", "CO2", "#0072B2"), ("pm25_ratio", "PM2.5", "#009E73"),
        ("sox_ratio", "SOx", "#D55E00")
    ]:
        axes[1].plot(x, result[col], "o-", label=label, color=color)
    axes[1].set_xlabel("Renewable share in grid (%)")
    axes[1].set_ylabel("EV upstream factor/current-grid factor")
    axes[1].set_title("(b) Upstream emission factors", loc="left", fontweight="bold")
    axes[1].legend(frameon=False)
    for ax in axes:
        ax.grid(True, linestyle=":", linewidth=0.5, color="0.8")
    for ext in ("png", "pdf", "svg", "eps"):
        fig.savefig(OUT_FIG.with_suffix(f".{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
