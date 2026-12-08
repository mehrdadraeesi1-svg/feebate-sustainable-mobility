"""Per-technology detail at every pooled strategic point (Issue 3/11): 2039 sales shares, rebate, fee,
additional support, and the fiscal reconciliation (Table 1) for each point. Output: figures_v3/."""
from pathlib import Path
import pandas as pd
from config import CYCLES_V3, FrameworkConfig
from policy_model_v3 import FeebatePolicy, MarketSettings, build_technology_table, load_rates, paired_assessment

HERE = Path(__file__).resolve().parent; RES = HERE.parent / "results"; OUT = HERE.parent / "figures_v3"
NAMES = {"ICE": "Gasoline", "EV": "EV", "ICE_CNG": "CNG", "HEV": "Gasoline HEV", "HEV_CNG": "CNG HEV", "FCHEV": "FCHEV", "LPG": "LPG"}
cfg, ms = FrameworkConfig(), MarketSettings()
rates = load_rates(HERE.parent / "baseline_subsidy_rates.json")
rows, recs = [], []
for var, mode in [("multiseed_v3_main_final3", "fleet_average"), ("multiseed_v3_rebate_only_final3", "baseline_car")]:
    for c, f in CYCLES_V3.items():
        tt = build_technology_table(pd.read_csv(f), rates, cfg.opt.sci_weights, ms)
        for p in pd.read_csv(RES / var / f"{c}_pooled_strategic_points.csv").itertuples():
            pol = FeebatePolicy(p.rebate_pivot, p.fuel_pivot, p.fee_rate, rebate_cap_share=cfg.opt.rebate_cap_share,
                                fee_cap_share=cfg.opt.fee_cap_share, fee_threshold_mode=mode)
            res, base, rec = paired_assessment(tt, pol, ms)
            assert abs(rec["incremental_cost_pv"] - p.net_cost_usd) < 1e3, (c, p.point, rec["incremental_cost_pv"], p.net_cost_usd)
            t = res.technology.set_index("model"); b = base.technology.set_index("model")
            for m in t.index:
                rows.append(dict(variant=mode, cycle=c, point=p.point, vehicle=NAMES[m], SCI_pre=t.at[m, "SCI_pre_transfer"],
                                 rebate_usd=t.at[m, "rebate_usd"], fee_usd=t.at[m, "fee_usd"],
                                 support_fraction=t.at[m, "additional_support_fraction"],
                                 share2039_pct=100 * t.at[m, "share_target_year"], share2039_no_feebate_pct=100 * b.at[m, "share_target_year"]))
            recs.append(dict(variant=mode, cycle=c, point=p.point, rebate_pivot=p.rebate_pivot, fuel_pivot=p.fuel_pivot,
                             fee_rate=p.fee_rate, **{k: (v / 1e9 if k.endswith("_pv") else v) for k, v in rec.items()}))
pd.DataFrame(rows).round(4).to_csv(OUT / "Strategic_points_technology_detail.csv", index=False)
r = pd.DataFrame(recs); r.round(4).to_csv(OUT / "Table1_reconciliation_all_points.csv", index=False)
print(r[r.variant == "fleet_average"].round(3).to_string(index=False))
d = pd.DataFrame(rows); x = d[(d.variant == "fleet_average")]
print(x.pivot_table(index=["cycle", "point"], columns="vehicle", values="share2039_pct").round(1).to_string())
print(x[x.point=="Maximum_Sustainability"].pivot_table(index="cycle", columns="vehicle", values="rebate_usd").round(0).to_string())
print(x[x.point=="Maximum_Profit"].pivot_table(index="cycle", columns="vehicle", values="fee_usd").round(0).to_string())
