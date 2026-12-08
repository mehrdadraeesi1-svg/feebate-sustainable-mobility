"""Supplementary Tables S11-S21 (revision 3). Compiles the final3 outputs; S12 is evaluated here.
All costs are present values to 2025 in USD billion (incremental policy cost incl. price-gap subsidy)."""
from pathlib import Path
import pandas as pd
from config import CYCLES_V3, FrameworkConfig
from policy_model_v3 import FeebatePolicy, MarketSettings, build_technology_table, load_rates, paired_assessment

HERE = Path(__file__).resolve().parent; RES = HERE.parent / "results"; FIG = HERE.parent / "figures_v3"
OUT = RES / "supplementary_r3"; OUT.mkdir(exist_ok=True)
VAR = {"multiseed_v3_main_final3": "fleet_average", "multiseed_v3_rebate_only_final3": "baseline_car"}
cfg, ms = FrameworkConfig(), MarketSettings()
rates = load_rates(HERE.parent / "baseline_subsidy_rates.json")
r3 = lambda d: d.round(4)

# S11 pillar spread / effective influence (central inventory, USD 20/t)
r3(pd.read_csv(RES / "rev3_carbon_sweep" / "pillar_effective_influence.csv")).to_csv(OUT / "S11_pillar_effective_influence.csv", index=False)

# S12 fee-cap sensitivity at every pooled strategic point (policy vectors held fixed, not re-optimised)
rows = []
for var, mode in VAR.items():
    for c, f in CYCLES_V3.items():
        tt = build_technology_table(pd.read_csv(f), rates, cfg.opt.sci_weights, ms)
        for p in pd.read_csv(RES / var / f"{c}_pooled_strategic_points.csv").itertuples():
            for cap in (0.10, 0.20, 0.30):
                pol = FeebatePolicy(p.rebate_pivot, p.fuel_pivot, p.fee_rate, rebate_cap_share=cfg.opt.rebate_cap_share,
                                    fee_cap_share=cap, fee_threshold_mode=mode)
                res, base, rec = paired_assessment(tt, pol, ms)
                if cap == 0.30:
                    assert abs(rec["incremental_cost_pv"] - p.net_cost_usd) < 1e3
                t = res.technology
                rows.append(dict(fee_threshold=mode, cycle=c, point=p.point, fee_cap_share=cap,
                                 n_tech_at_fee_cap=int((t["fee_share_of_price"] >= cap - 1e-9).sum()),
                                 fees_bn=rec["fees_pv"] / 1e9, rebates_bn=rec["rebates_pv"] / 1e9,
                                 incremental_cost_bn=rec["incremental_cost_pv"] / 1e9,
                                 fleet_sci_2039=rec["fleet_sci_policy"],
                                 top_sales_2039=t.set_index("model")["share_target_year"].idxmax()))
s12 = pd.DataFrame(rows)
ref = s12[s12.fee_cap_share == 0.30].set_index(["fee_threshold", "cycle", "point"])["incremental_cost_bn"]
s12["cost_change_vs_30pct_bn"] = s12.incremental_cost_bn - s12.set_index(["fee_threshold", "cycle", "point"]).index.map(ref)
r3(s12).to_csv(OUT / "S12_fee_cap_sensitivity.csv", index=False)

# S13 reconciliation, all strategic points, both thresholds
pd.read_csv(FIG / "Table1_reconciliation_all_points.csv").to_csv(OUT / "S13_reconciliation_all_points.csv", index=False)
# S14 TDC-3 recording gap
r3(pd.read_csv(RES / "rev3_tdc3_nogap" / "tdc3_nogap_fixed_policy.csv")).to_csv(OUT / "S14_tdc3_gap_sensitivity.csv", index=False)
a = pd.read_csv(RES / "rev3_tdc3_nogap" / "vehicle_TDC-3_main.csv")[["name", "initial_fuel_consumption"]]
b = pd.read_csv(RES / "rev3_tdc3_nogap" / "vehicle_TDC-3_nogap.csv")[["name", "initial_fuel_consumption"]]
e = a.merge(b, on="name", suffixes=("_recorded", "_gap_removed"))
e["change_pct"] = 100 * (e.initial_fuel_consumption_gap_removed / e.initial_fuel_consumption_recorded - 1)
r3(e).to_csv(OUT / "S14b_tdc3_energy_use.csv", index=False)
# S15 TCO without existing subsidy
for n in ("Table4_TCO_vs_gasoline_S_unsubsidised.csv", "Table5_TCO_vs_WLTC_S_unsubsidised.csv"):
    pd.read_csv(FIG / n).to_csv(OUT / ("S15_" + n.replace("_S_unsubsidised", "")), index=False)
# S16 technology detail at every strategic point
pd.read_csv(FIG / "Strategic_points_technology_detail.csv").to_csv(OUT / "S16_strategic_points_technology_detail.csv", index=False)
# S17 fiscal-gap definitions, both thresholds
g = pd.concat([pd.read_csv(RES / "rev3_fiscal_gap_fixed_policy" / f"gap_{v}.csv").assign(fee_threshold=m) for v, m in VAR.items()])
r3(g.drop(columns="variant")).to_csv(OUT / "S17_fiscal_gap_definitions.csv", index=False)
ci = pd.concat([pd.read_csv(RES / v / "fiscal_information_gap_ci95.csv").assign(fee_threshold=m) for v, m in VAR.items()])
for col in [x for x in ci.columns if x.endswith("_usd")]:
    ci[col.replace("_usd", "_bn")] = ci.pop(col) / 1e9
r3(ci).to_csv(OUT / "S17b_separately_optimised_gap_seed_ci.csv", index=False)
# S18 carbon value
t10 = pd.read_csv(RES / "rev3_table10" / "table10_sensitivities.csv")
r3(t10[t10.parameter == "carbon_usd_t"].drop(columns="parameter").rename(columns={"value": "carbon_usd_t"})).to_csv(OUT / "S18a_carbon_gap_wltc_max_sci_policy.csv", index=False)
cs = pd.read_csv(RES / "rev3_carbon_sweep" / "carbon_sweep.csv")
keep = ["scenario", "cycle", "carbon_usd_t", "rank1_SCI", "rank2_SCI", "top_share_2039", "top_share_pct", "share_EV", "incremental_cost_bn"]
cs = cs[keep].assign(EV_share_2039_pct=lambda d: 100 * d.pop("share_EV"))
r3(cs).to_csv(OUT / "S18b_carbon_ranking_fixed_policy.csv", index=False)
pd.read_csv(RES / "rev3_carbon_sweep" / "switching_values.csv").round(2).to_csv(OUT / "S18c_switching_values.csv", index=False)
# S19 hybrid fuel-use error
r3(pd.read_csv(RES / "rev3_hev_sensitivity" / "hev_sensitivity.csv")).to_csv(OUT / "S19_hybrid_fuel_use_error.csv", index=False)
# S20 Defra location categories at the WLTC-designed policies
r3(pd.read_csv(RES / "rev3_defra_location" / "fixed_wltc_policy.csv").assign(fee_threshold=lambda x: x.pop("variant").map(VAR))).to_csv(OUT / "S20_defra_location.csv", index=False)
# S21 GREET1 stage inventory cross-check
d = RES / "rev3_greet1_stage_inventory"
r3(pd.read_csv(d / "iran_grid_proxy.csv")).to_csv(OUT / "S21a_iran_grid_proxy.csv", index=False)
st = pd.read_csv(d / "stage_emissions.csv")
st["ratio_main_to_greet1"] = st.previous_r3_g_km / st.total_g_km
r3(st.drop(columns=["pathway", "source_cells"])).to_csv(OUT / "S21b_stage_emissions.csv", index=False)
r3(pd.read_csv(d / "fixed_wltc_policy.csv").assign(fee_threshold=lambda x: x.pop("variant").map(VAR))).to_csv(OUT / "S21c_fixed_wltc_policy.csv", index=False)
print(sorted(p.name for p in OUT.glob("*.csv")))
x = s12[s12.fee_threshold == "fleet_average"]
print(x.pivot_table(index=["cycle", "point"], columns="fee_cap_share", values=["incremental_cost_bn", "n_tech_at_fee_cap"]).round(3).to_string())
y = s12[s12.fee_threshold == "baseline_car"]
print("baseline_car max |change|:", y.cost_change_vs_30pct_bn.abs().max().round(4))
