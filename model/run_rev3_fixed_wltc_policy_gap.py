"""Issue 10: Fiscal Information Gap at a FIXED, WLTC-selected policy.

For each strategic point, the WLTC-optimised policy (mean over 5 seeds) is evaluated
under every Tehran profile.  Gap = outcome(profile) - outcome(WLTC) at the same policy.
Also reports the separately optimised gap (old definition) for comparison.
Outputs: ../results/rev3_fiscal_gap_fixed_policy/
"""
import sys
from pathlib import Path
import pandas as pd
from config import CYCLES_V3, FrameworkConfig
from policy_model_v3 import FeebatePolicy, MarketSettings, build_technology_table, paired_assessment, load_rates

HERE = Path(__file__).resolve().parent
RES = HERE.parent / "results"


def run(variant, mode):
    out = RES / "rev3_fiscal_gap_fixed_policy"; out.mkdir(parents=True, exist_ok=True)
    cfg = FrameworkConfig(); rates = load_rates(HERE.parent / "baseline_subsidy_rates.json"); ms = MarketSettings()
    s = pd.read_csv(RES / variant / "all_strategic_points_by_seed.csv")
    pts = s.groupby(["cycle", "point"])[["rebate_pivot", "fuel_pivot", "fee_rate", "net_cost_usd", "SCI"]].mean()
    rows = []
    for point in ["Maximum_Sustainability", "Optimal_Compromise", "Maximum_Profit"]:
        x = pts.loc[("WLTC", point)]
        pol = FeebatePolicy(x.rebate_pivot, x.fuel_pivot, x.fee_rate, rebate_cap_share=cfg.opt.rebate_cap_share,
                            fee_cap_share=cfg.opt.fee_cap_share, fee_threshold_mode=mode)
        res = {}
        for cyc, fn in CYCLES_V3.items():
            tt = build_technology_table(pd.read_csv(fn), rates, cfg.opt.sci_weights, ms)
            _, _, rec = paired_assessment(tt, pol, ms); res[cyc] = rec
        for cyc in CYCLES_V3:
            rows.append({"variant": variant, "point": point, "cycle": cyc,
                         "fixed_WLTC_policy_cost_bn": res[cyc]["incremental_cost_pv"] / 1e9,
                         "gap_fixed_policy_bn": (res[cyc]["incremental_cost_pv"] - res["WLTC"]["incremental_cost_pv"]) / 1e9,
                         "fleet_SCI_fixed_policy": res[cyc]["fleet_sci_policy"],
                         "own_optimum_cost_bn": pts.loc[(cyc, point), "net_cost_usd"] / 1e9,
                         "gap_separately_optimised_bn": (pts.loc[(cyc, point), "net_cost_usd"] - pts.loc[("WLTC", point), "net_cost_usd"]) / 1e9})
    df = pd.DataFrame(rows); df.to_csv(out / f"gap_{variant}.csv", index=False); return df


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    for v, m in [("multiseed_v3_main_final3", "fleet_average"), ("multiseed_v3_rebate_only_final3", "baseline_car")]:
        print(run(v, m).round(4).to_string(index=False))
