"""R3 Figure 8 (pre-transfer SCI per technology) and Tables 6-8 (fixed-policy market results).

Source: results/rev3_fixed_policy_inventory_v3 (run_rev3_fixed_policy.py --inventory v3).
SCI is computed before the new feebate transfers, so it is a property of each technology and cycle
(not of a year); the 2039 values in R2 are replaced by these time-invariant values.
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "results" / "rev3_fixed_policy_inventory_v3"
OUT = HERE.parent / "figures_v3"; OUT.mkdir(exist_ok=True)
NAMES = {"ICE": "Gasoline", "EV": "EV", "ICE_CNG": "CNG", "HEV": "Gasoline HEV", "HEV_CNG": "CNG HEV",
         "FCHEV": "FCHEV", "LPG": "LPG"}
VEH = ["Gasoline", "CNG", "LPG", "Gasoline HEV", "CNG HEV", "EV", "FCHEV"]
CYC = ["WLTC", "TDC-1", "TDC-2", "TDC-3"]
SCN = ["Balanced", "Economy-Focused", "Environment-Focused"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]; HATCH = ["", "//", "..", "xx"]


def main():
    det = pd.read_csv(SRC / "technology_detail.csv"); det["vehicle"] = det.model.map(NAMES)
    summ = pd.read_csv(SRC / "summary.csv")
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})
    fig, axs = plt.subplots(3, 1, figsize=(9, 10), sharex=True, sharey=True)
    for ax, s, L in zip(axs, SCN, "abc"):
        p = det[det.scenario == s].pivot(index="vehicle", columns="cycle", values="SCI_pre_transfer").loc[VEH, CYC]
        x = np.arange(len(VEH)); w = .19
        for i, c in enumerate(CYC):
            ax.bar(x + (i - 1.5) * w, p[c], w, label=c, color=COLORS[i], hatch=HATCH[i], edgecolor="black", linewidth=.35, zorder=3)
        ax.axhline(0.5, color="black", ls="--", lw=.8, zorder=4)
        ax.text(-0.45, 0.93, "dashed line: baseline gasoline car (SCI = 0.5)", ha="left", va="bottom", fontsize=8)
        ax.set_title(f"({L}) {s}"); ax.set_ylabel("Pre-transfer SCI"); ax.set_ylim(0, 1)
        ax.grid(axis="y", alpha=.25, zorder=0)
    axs[-1].set_xticks(np.arange(len(VEH))); axs[-1].set_xticklabels([v.replace(" ", "\n") for v in VEH])
    fig.legend(*axs[0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=[0, 0, 1, .96])
    for ext in ("png", "pdf", "svg", "eps"): fig.savefig(OUT / f"Fig8_SCI_by_technology.{ext}", dpi=300, bbox_inches="tight")
    det[["scenario", "cycle", "vehicle", "pillar_consumer", "pillar_environment", "pillar_government", "SCI_pre_transfer"]] \
        .round(4).to_csv(OUT / "Fig8_SCI_values.csv", index=False)

    for k, s in zip((6, 7, 8), SCN):
        d = summ[summ.scenario == s].set_index("cycle").loc[CYC]
        t = pd.DataFrame({
            "Dominant tech. 1": d.top_technology.map(NAMES), "Share (%)": d.top_share_pct.round(1),
            "Dominant tech. 2": d.second_technology.map(NAMES), "Share (%) ": d.second_share_pct.round(1),
            "Fleet SCI 2039 (policy)": d.fleet_sci_policy.round(3), "Fleet SCI 2039 (no feebate)": d.fleet_sci_baseline.round(3),
            "Rebates PV (bn)": d.rebates_pv_bn_usd.round(3), "Fees PV (bn)": d.fees_pv_bn_usd.round(3),
            "Additional support PV (bn)": d.additional_support_pv_bn_usd.round(3),
            "Change in existing subsidy PV (bn)": d.existing_subsidy_change_pv_bn_usd.round(3),
            "Incremental government cost PV (bn)": d.incremental_cost_pv_bn_usd.round(3)})
        t.to_csv(OUT / f"Table{k}_{s}.csv")
        print(f"== Table {k} {s}"); print(t.to_string())


if __name__ == "__main__":
    main()
