"""R3 Figures 9-11 and Tables 9-10 from the final runs.

Fig 9  pooled Pareto fronts (multiseed_v3_*_final3), Fig 10 hypervolume trajectories,
Fig 11 one-way sensitivity (results/rev3_table10, TDC-2, fixed WLTC maximum-sustainability policy),
Fig S  fixed-WLTC-policy fiscal gap (results/rev3_fiscal_gap_fixed_policy).
Main = fleet-average fee threshold; '_S_rebate_only' = baseline-car threshold (supplementary).
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plot_multiseed_publication as pm

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"
OUT = HERE.parent / "figures_v3"; OUT.mkdir(exist_ok=True)
VARIANTS = {"": "multiseed_v3_main_final3", "_S_rebate_only": "multiseed_v3_rebate_only_final3"}
LABEL = {"discount_rate": "Discount rate (4-10%)", "beta_sci": "SCI steepness $\\beta$ (3-10)",
         "lambda_logit": "Logit concentration $\\lambda$ (10-25)", "adjustment_rho": "Fleet inertia $\\rho$ (0-0.95)",
         "carbon_usd_t": "Carbon value (USD 10-250/t)", "fossil_price_multiplier": "Fossil fuel price (1-2$\\times$)",
         "existing_subsidy_rate": "Existing fuel subsidy (0-95%)", "grid_renewable_share": "Grid renewable share (8.1-50%)",
         "lpg_reference_price": "LPG reference price (USD 0.31-0.57/L)"}


def pareto_and_hv(tag, var):
    pm.DATA, pm.OUT = RES / var, OUT
    # relabel: the objective is the incremental (paired) government cost, SCI is the 2039 fleet SCI
    orig_save = pm.save
    def save(fig, stem):
        for ax in fig.axes:
            if "government" in ax.get_ylabel(): ax.set_ylabel("Incremental cost (USD bn)")
            if ax.get_xlabel() == "Fleet-weighted SCI": ax.set_xlabel("Fleet-weighted SCI, 2039")
        orig_save(fig, {"Fig9_corrected_multiseed_pareto": "Fig9_pareto", "Fig10_corrected_hv_trajectories": "Fig10_hypervolume"}[stem] + tag)
    pm.save = save
    pm.pareto_figure(); pm.hypervolume_figure()
    pm.save = orig_save
    sp = pd.read_csv(RES / var / "strategic_points_ci95.csv")
    pooled = pd.concat([pd.read_csv(RES / var / f"{c}_pooled_strategic_points.csv") for c in pm.CYCLES])
    t9 = pooled.merge(sp, on=["cycle", "point"])
    t9 = pd.DataFrame({"cycle": t9.cycle, "point": t9.point.str.replace("_", " "),
                       "rebate pivot (USD)": t9.rebate_pivot.round(0), "fuel pivot": t9.fuel_pivot.round(3),
                       "fee rate": t9.fee_rate.round(2), "fleet SCI 2039 (pooled)": t9.SCI.round(3),
                       "cost (pooled, bn)": (t9.net_cost_usd / 1e9).round(2),
                       "cost seed mean (bn)": (t9.net_cost_usd_mean / 1e9).round(2),
                       "cost 95% CI half-width (bn)": (t9.net_cost_usd_ci95_halfwidth / 1e9).round(3)})
    t9.to_csv(OUT / f"Table9_strategic_points{tag}.csv", index=False)
    conv = pd.read_csv(RES / var / "convergence_metrics_ci95.csv")
    conv.round(5).to_csv(OUT / f"Table9b_convergence{tag}.csv", index=False)
    print(f"== Table 9{tag}"); print(t9.to_string(index=False))


def sensitivity():
    d = pd.read_csv(RES / "rev3_table10" / "table10_sensitivities.csv")
    d2 = d[(d.cycle == "TDC-2") & (d.parameter != "driving_cycle")]
    base = d[(d.parameter == "driving_cycle") & (d.cycle == "TDC-2")].iloc[0]
    rows = []
    for p, g in d2.groupby("parameter", sort=False):
        g = g.assign(v=pd.to_numeric(g.value))
        lo, hi = g.loc[g.v.idxmin()], g.loc[g.v.idxmax()]
        rows.append(dict(parameter=LABEL[p], key=p,
                         sci_low_end=lo.fleet_sci_2039, sci_high_end=hi.fleet_sci_2039,
                         cost_low_end_bn=lo.incremental_cost_bn, cost_high_end_bn=hi.incremental_cost_bn,
                         gap_low_end_bn=lo.gap_vs_wltc_bn, gap_high_end_bn=hi.gap_vs_wltc_bn,
                         gap_min_bn=g.gap_vs_wltc_bn.min(), gap_max_bn=g.gap_vs_wltc_bn.max(),
                         ev_share_low_end=lo.ev_sales_share_pct, ev_share_high_end=hi.ev_sales_share_pct,
                         top_sales_tech=",".join(sorted(g.top_sales_share.unique()))))
    t10 = pd.DataFrame(rows); t10.round(3).to_csv(OUT / "Table10_one_way_TDC2.csv", index=False)
    print("== Table 10 (TDC-2; base SCI %.3f, cost %.2f bn, gap %.2f bn)" % (base.fleet_sci_2039, base.incremental_cost_bn, base.gap_vs_wltc_bn))
    print(t10.drop(columns="key").round(3).to_string(index=False))
    pm.setup()
    t = t10.assign(span=(t10.cost_high_end_bn - t10.cost_low_end_bn).abs()).sort_values("span")
    fig, axs = plt.subplots(1, 3, figsize=(11, 4.0), sharey=True, constrained_layout=True)
    y = np.arange(len(t))
    for ax, (lo, hi, b, lab) in zip(axs, [("sci_low_end", "sci_high_end", base.fleet_sci_2039, "(a) Fleet SCI, 2039"),
                                          ("cost_low_end_bn", "cost_high_end_bn", base.incremental_cost_bn, "(b) Incremental policy cost incl.\nprice-gap subsidy (USD bn)"),
                                          ("gap_low_end_bn", "gap_high_end_bn", base.gap_vs_wltc_bn, "(c) Gap vs WLTC (USD bn)")]):
        for yi, (l, h) in enumerate(zip(t[lo], t[hi])):
            ax.barh(yi, l - b, left=b, color="#0072B2", height=.6, edgecolor="black", lw=.4)
            ax.barh(yi, h - b, left=b, color="#D55E00", height=.6, edgecolor="black", lw=.4)
        ax.axvline(b, color="black", lw=.8); ax.set_title(lab, loc="left", fontweight="bold")
        ax.grid(axis="x", ls=":", lw=.45, color="0.8")
    axs[0].set_yticks(y); axs[0].set_yticklabels(t.parameter)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color="#0072B2", label="Low end of range"), Patch(color="#D55E00", label="High end of range")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.06))
    for ext in ("png", "pdf", "svg", "eps"): fig.savefig(OUT / f"Fig11_one_way_sensitivity.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def fixed_policy_gap():
    pm.setup()
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, constrained_layout=True)
    for ax, (tag, var), title in zip(axs, VARIANTS.items(), ["(a) Fee threshold: fleet average", "(b) Fee threshold: baseline car"]):
        g = pd.read_csv(RES / "rev3_fiscal_gap_fixed_policy" / f"gap_{var}.csv")
        g = g[g.cycle != "WLTC"]
        pts = ["Maximum_Sustainability", "Optimal_Compromise", "Maximum_Profit"]
        x = np.arange(3); w = .25
        for i, p in enumerate(pts):
            v = g[g.point == p].set_index("cycle").loc[["TDC-1", "TDC-2", "TDC-3"], "gap_fixed_policy_bn"]
            b = ax.bar(x + (i - 1) * w, v, w, label=p.replace("_", " "), edgecolor="black", lw=.4)
            ax.bar_label(b, fmt="%.2f", fontsize=7, padding=1)
        ax.set_xticks(x); ax.set_xticklabels(["TDC-1", "TDC-2", "TDC-3"]); ax.axhline(0, color="black", lw=.7)
        ax.set_title(title, loc="left", fontweight="bold"); ax.grid(axis="y", ls=":", lw=.45, color="0.8")
    axs[0].set_ylabel("Cost of the WLTC-designed policy\nminus WLTC (USD billion)")
    axs[0].legend(frameon=False, fontsize=7)
    for ext in ("png", "pdf", "svg", "eps"): fig.savefig(OUT / f"FigS_fixed_WLTC_policy_gap.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    for tag, var in VARIANTS.items(): pareto_and_hv(tag, var)
    sensitivity(); fixed_policy_gap()
