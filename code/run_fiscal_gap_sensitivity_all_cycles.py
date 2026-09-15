"""Deterministic one-way sensitivity of cycle-specific fiscal information gaps.

The policy vector is held fixed at the same Balanced mid-range pivot used in
the manuscript's one-way sensitivity analysis.  Consequently these sweeps
measure parameter sensitivity, not optimizer sampling uncertainty; random-seed
confidence intervals are therefore not applicable to these deterministic runs.
"""

from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from config import FrameworkConfig
from sensitivity import _run, DEFAULT_POLICY, FOSSIL_FUELS


CYCLE_ORDER = ["WLTC", "TDC-1", "TDC-2", "TDC-3"]
LOCAL_CYCLES = CYCLE_ORDER[1:]
COLORS = {"TDC-1": "#0072B2", "TDC-2": "#E69F00", "TDC-3": "#009E73"}
RAW_CYCLES = {
    "TDC-1": "shahab_cycle_vel_time.csv",
    "TDC-2": "tehran_sin725_cycle_vel_time.csv",
    "TDC-3": "tehran1_cycle_vel_time.csv",
}
PROFILE_SOURCES = {
    "TDC-1": {
        "data_source": "Previously published observed Tehran profile",
        "prior_published_use": "Mafi et al. (2022), doi:10.1016/j.jclepro.2021.130176",
    },
    "TDC-2": {
        "data_source": "Previously published authors' observed Tehran profile",
        "prior_published_use": "Raeesi and Shojaeefard (full bibliographic entry to be inserted)",
    },
    "TDC-3": {
        "data_source": "Previously published authors' observed Tehran profile",
        "prior_published_use": "Raeesi and Shojaeefard (full bibliographic entry to be inserted)",
    },
}


def load_cycles():
    cfg = FrameworkConfig()
    return {cycle: pd.read_csv(cfg.cycles[cycle]) for cycle in CYCLE_ORDER}


def run_sweeps(cycles):
    rows = []
    settings = {
        "discount_rate": [("discount_rate", x) for x in (0.04, 0.06, 0.08, 0.10)],
        "fuel_price_multiplier": [("price_multiplier", x) for x in (1.0, 1.25, 1.5, 2.0)],
    }
    for analysis, values in settings.items():
        for parameter, value in values:
            for cycle, base_df in cycles.items():
                df = base_df.copy()
                overrides = {}
                if analysis == "discount_rate":
                    overrides["discount_rate"] = value
                else:
                    mask = df["fuel_type"].isin(FOSSIL_FUELS)
                    df.loc[mask, "fuel_price"] *= value
                sci, net, shares, swing = _run(df, DEFAULT_POLICY, **overrides)
                rows.append({
                    "analysis": analysis,
                    "parameter": parameter,
                    "value": value,
                    "cycle": cycle,
                    "SCI_2039": sci,
                    "net_cost_usd": net,
                    "share_swing_pp": swing,
                    "dominant_technology": shares.idxmax(),
                    "dominant_share_pct": shares.max(),
                })
    cycle_results = pd.DataFrame(rows)
    gap_rows = []
    for (analysis, parameter, value), group in cycle_results.groupby(
        ["analysis", "parameter", "value"], sort=False
    ):
        by_cycle = group.set_index("cycle")
        wltc_cost = by_cycle.loc["WLTC", "net_cost_usd"]
        for cycle in LOCAL_CYCLES:
            gap_rows.append({
                "analysis": analysis,
                "parameter": parameter,
                "value": value,
                "local_cycle": cycle,
                "local_net_cost_usd": by_cycle.loc[cycle, "net_cost_usd"],
                "WLTC_net_cost_usd": wltc_cost,
                "fiscal_information_gap_usd": by_cycle.loc[cycle, "net_cost_usd"] - wltc_cost,
                "local_SCI_2039": by_cycle.loc[cycle, "SCI_2039"],
                "WLTC_SCI_2039": by_cycle.loc["WLTC", "SCI_2039"],
            })
    return cycle_results, pd.DataFrame(gap_rows)


def plot_gaps(gaps, out_dir):
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10,
        "legend.fontsize": 8, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    })
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), constrained_layout=True)
    panels = [
        ("discount_rate", "Discount rate (%)", lambda x: x * 100),
        ("fuel_price_multiplier", "Fossil-fuel price multiplier", lambda x: x),
    ]
    for ax, (analysis, xlabel, transform) in zip(axes, panels):
        d = gaps[gaps["analysis"] == analysis]
        for cycle in LOCAL_CYCLES:
            s = d[d["local_cycle"] == cycle].sort_values("value")
            ax.plot(transform(s["value"]), s["fiscal_information_gap_usd"] / 1e9,
                    marker="o", linewidth=1.7, markersize=4.5,
                    color=COLORS[cycle], label=cycle)
        ax.axhline(0, color="0.35", linewidth=0.8, linestyle="--")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Fiscal information gap (USD billion)")
        ax.grid(True, color="0.88", linewidth=0.6)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("(a) Discount-rate sensitivity")
    axes[1].set_title("(b) Fuel-price sensitivity")
    axes[1].legend(frameon=False, loc="best")
    for ext in ("png", "pdf", "svg", "eps"):
        fig.savefig(out_dir / f"Fig_S1_fiscal_gap_sensitivity.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)


def export_cycle_traces(out_dir):
    source_dir = Path(__file__).resolve().parents[2] / "rev" / "figure_scripts"
    meta = []
    for cycle, filename in RAW_CYCLES.items():
        raw = pd.read_csv(source_dir / filename, skiprows=2)
        raw = raw.iloc[1:].apply(pd.to_numeric, errors="coerce").dropna()
        trace = pd.DataFrame({
            "time_s": raw.iloc[:, 0].astype(float),
            "speed_m_per_s": raw.iloc[:, 1].astype(float),
        })
        trace["speed_km_per_h"] = trace["speed_m_per_s"] * 3.6
        trace.to_csv(out_dir / f"Data_S_{cycle}_time_speed.csv", index=False)
        time = trace["time_s"].to_numpy()
        speed = trace["speed_m_per_s"].to_numpy()
        distance_km = float(__import__("numpy").trapezoid(speed, time) / 1000)
        duration_s = float(time.max() - time.min())
        meta.append({
            "profile": cycle,
            "original_source_file": filename,
            "data_source": PROFILE_SOURCES[cycle]["data_source"],
            "prior_published_use": PROFILE_SOURCES[cycle]["prior_published_use"],
            "selection_method": "Previously selected individual observed trip; no selection performed in present study",
            "construction_in_present_study": "None; reused as an exogenous time-speed input",
            "duration_s": duration_s,
            "distance_km": distance_km,
            "maximum_speed_km_per_h": float(trace["speed_km_per_h"].max()),
            "mean_speed_km_per_h": distance_km / duration_s * 3600,
            "idle_share_pct_speed_below_0_1_m_per_s": float((speed < 0.1).mean() * 100),
        })
    pd.DataFrame(meta).to_csv(out_dir / "Table_S3_driving_profile_provenance.csv", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../supplementary_corrected")
    args = ap.parse_args()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    cycle_results, gaps = run_sweeps(load_cycles())
    cycle_results.to_csv(out_dir / "Table_S1_cycle_sensitivity_results.csv", index=False)
    gaps.to_csv(out_dir / "Table_S2_fiscal_information_gap_sensitivity.csv", index=False)
    plot_gaps(gaps, out_dir)
    export_cycle_traces(out_dir)
    print(gaps.to_string(index=False))
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
