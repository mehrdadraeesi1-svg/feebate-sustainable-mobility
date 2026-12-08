"""Supplementary Tables S1-S10 (revision 3 versions). Output: results/supplementary_r3/."""
from pathlib import Path
import pandas as pd
from car_model_optimized import DAMAGE_FACTORS_USD_PER_G
from config import CYCLES_V3, FrameworkConfig
from policy_model_v3 import FeebatePolicy, MarketSettings, build_technology_table, load_rates, paired_assessment
from run_rev3_defra_location import DEFRA

HERE = Path(__file__).resolve().parent; ROOT = HERE.parent; RES = ROOT / "results"; FIG = ROOT / "figures_v3"
OUT = RES / "supplementary_r3"; OUT.mkdir(exist_ok=True)
R2 = ROOT / "manuscript" / "_supp_r2"
PHEV = ROOT.parents[1] / "Result_cycle" / "PHEV" / "calibration_argonne"
cfg, ms = FrameworkConfig(), MarketSettings()
rates = load_rates(ROOT / "baseline_subsidy_rates.json")
r4 = lambda d: d.round(4)
UNIT = {"Gasoline": "L/100 km", "EV": "kWh/100 km (at charging inlet)", "CNG": "m³/100 km", "Gasoline HEV": "L/100 km (charge-balanced)",
        "CNG HEV": "m³/100 km (charge-balanced)", "FCHEV": "g H2/100 km (charge-balanced)", "LPG": "L/100 km"}

# S1 / S2 one-way sensitivities, all cycles
t10 = pd.read_csv(RES / "rev3_table10" / "table10_sensitivities.csv")
r4(t10).to_csv(OUT / "S1_one_way_sensitivity_all_cycles.csv", index=False)
g = t10[t10.parameter != "driving_cycle"].pivot_table(index=["parameter", "value"], columns="cycle", values="gap_vs_wltc_bn", sort=False)
r4(g[["TDC-1", "TDC-2", "TDC-3"]].reset_index()).to_csv(OUT / "S2_fiscal_gap_by_sensitivity.csv", index=False)

# S3 profile provenance
k = pd.read_csv(FIG / "Table2_Fig1_kinematics_1s.csv")
src = {"WLTC": "UN GTR No. 15, Class 3b (standard laboratory cycle)",
       "TDC-1": "Observed Tehran profile, previously published by Mafi et al. (2022)",
       "TDC-2": "Observed Tehran trip of the authors, previously published by Shojaeefard and Raeesi (2024)",
       "TDC-3": "Observed Tehran trip of the authors, previously published by Shojaeefard and Raeesi (2024)"}
note = {"WLTC": "-", "TDC-1": "Reused unchanged as an exogenous input",
        "TDC-2": "Reused unchanged; distributed with the code release",
        "TDC-3": "Reused unchanged; 174-s GPS gap (t = 531-705 s) between two zero-speed samples, simulated as standstill (gap-removed case in Table S14)"}
k.insert(1, "source", k.cycle.map(src)); k["treatment_in_this_study"] = k.cycle.map(note)
k.to_csv(OUT / "S3_driving_profile_provenance.csv", index=False)

# S4 validation
v = pd.read_csv(PHEV / "validation_summary_7cycles.csv")
rows = []
for x in v.itertuples():
    rows.append(dict(powertrain="Gasoline HEV (2021 Hyundai Sonata Hybrid)", test=x.argonne.split("_")[0] + f" (Argonne D3 {x.argonne.split('_')[1]})",
                     role=x.role.replace("Blind Validation", "Not used in calibration"), metric="Fuel use (L/100 km)",
                     reference=x.L_100km_argonne, simulated=x.L_100km_model, error_raw_pct=x.fuel_err_pct,
                     reference_charge_corrected=x.L_100km_CS_argonne, simulated_charge_corrected=x.L_100km_CS_model,
                     error_charge_corrected_pct=x.fuel_err_CS_pct, source="Argonne National Laboratory (2022), D3"))
rows.append(dict(powertrain="Gasoline (Samand EF7)", test="NEDC", role="Comparison", metric="Fuel use (L/100 km)",
                 reference=7.49, simulated=7.35, error_raw_pct=100 * (7.35 / 7.49 - 1), source="Reported NEDC value of the reference car"))
rows.append(dict(powertrain="BEV (BYD Dolphin Active, 44.9 kWh)", test="WLTP combined / WLTC", role="Comparison with official value",
                 metric="Electricity use at charging inlet (kWh/100 km)", reference=15.2, simulated=14.49,
                 error_raw_pct=100 * (14.49 / 15.2 - 1), source="BYD Europe (2024); UN Regulation No 154 (AC recharge energy)"))
import numpy as np
from make_fig3_energy_by_state import read_results
MB = ROOT / "miri_2017_validation_runs_backup"
fc = pd.read_csv(MB / "validation_per_test.csv")
fcr = fc.set_index("test")
for exp, label, tid in (("WLTC_Argonne", "WLTP", 61712046), ("HWFET", "HWY", 61712012), ("NEDC", "NEDC", 61712043)):
    t, col = read_results(MB / f"FuelCellSystemIntegration_.{exp}.exp")
    v, h, soc = col(r"v5@vehicle_2"), col(r"conso@FC"), col(r"soc@BatPackGene_2")
    dist = np.trapezoid(v, t) / 1000
    dE = (soc[0] - soc[-1]) / 100 * 1.5925            # kWh net battery discharge
    sim, simc = 100 * (h[-1] - h[0]) / dist, 100 * (h[-1] - h[0] + 50 * dE) / dist
    ref = 100 * fcr.at[tid, "H2_meas_g"] / fcr.at[tid, "dist_km"]
    rows.append(dict(powertrain="FCHEV (Toyota Mirai, 1st generation)", test=f"{label} (Argonne D3 {tid}, 2016 Mirai)",
                     role="Vehicle-level comparison", metric="Hydrogen use (g/100 km)", reference=ref, simulated=sim,
                     error_raw_pct=100 * (sim / ref - 1), reference_charge_corrected=ref, simulated_charge_corrected=simc,
                     error_charge_corrected_pct=100 * (simc / ref - 1), source="Chehrmonavari and Raeesi (2026); Argonne D3"))
for x in fc.itertuples():
    rows.append(dict(powertrain="FCHEV fuel-cell system tables", test=f"{x.name} (Argonne D3 {x.test})", role="Component fit",
                     metric="Hydrogen mass (g)", reference=x.H2_meas_g, simulated=x.H2_pred_g, error_raw_pct=x.H2_err_pct,
                     source="Argonne D3 2016 Mirai; fit of H2 use vs stack current"))
r4(pd.DataFrame(rows)).to_csv(OUT / "S4_vehicle_model_validation.csv", index=False)

# S5 energy use of every technology in every cycle (policy-model input)
e = []
for c, f in CYCLES_V3.items():
    for x in pd.read_csv(f).itertuples():
        e.append(dict(cycle=c, technology=x.name, unit=UNIT[x.name], energy_use=x.initial_fuel_consumption,
                      co2_kg_km=x.co2_emissions, co_g_km=x.co_emissions, nox_mg_km=x.nox_emissions,
                      pm25_mg_km=x.pm25_emissions, sox_mg_km=x.sox_emissions))
e = pd.DataFrame(e); r4(e).to_csv(OUT / "S5_energy_use_and_inventory_all_cycles.csv", index=False)

# S6 damage-cost factors (USD 2024 per g)
lowhigh = pd.read_csv(R2 / "Table_S6_damage_cost_factors.csv")
lowhigh = lowhigh[lowhigh.method.isin(["defra_low", "defra_central", "defra_high"])].copy()
for s, ff in DAMAGE_FACTORS_USD_PER_G.items():
    row = lowhigh[(lowhigh.method == "defra_central") & (lowhigh.source == s)].iloc[0]
    assert all(abs(row[p] - ff[p]) < 1e-12 for p in ff), "central factors differ from model"
loc = []
for sc in ("inner_conurbation", "inner_london"):
    for s, ff in DAMAGE_FACTORS_USD_PER_G.items():
        d = dict(method=f"defra_{sc}_road_share", source=s, co=0.0, sox=ff["sox"])
        for p in ("nox", "pm25"): d[p] = DAMAGE_FACTORS_USD_PER_G["upstream"][p] * DEFRA[sc][p] / DEFRA["national"][p]
        loc.append(d)
s6 = pd.concat([lowhigh, pd.DataFrame(loc)])[["method", "source", "co", "nox", "pm25", "sox"]]
s6.to_csv(OUT / "S6_damage_cost_factors.csv", index=False)

# S7 low/high damage costs at the WLTC-designed strategic policies
seeds = {}
rows = []
for var, mode in {"multiseed_v3_main_final3": "fleet_average"}.items():
    sp = pd.read_csv(RES / var / "all_strategic_points_by_seed.csv")
    w = sp[sp.cycle == "WLTC"].groupby("point")[["rebate_pivot", "fuel_pivot", "fee_rate"]].mean()
    for method in ("defra_low", "defra_central", "defra_high"):
        f = {s: lowhigh[(lowhigh.method == method) & (lowhigh.source == s)].iloc[0][["co", "nox", "pm25", "sox"]].astype(float).to_dict()
             for s in ("tailpipe", "upstream")}
        for point, p in w.iterrows():
            pol = FeebatePolicy(p.rebate_pivot, p.fuel_pivot, p.fee_rate, rebate_cap_share=cfg.opt.rebate_cap_share,
                                fee_cap_share=cfg.opt.fee_cap_share, fee_threshold_mode=mode)
            out = {}
            for c, fn in CYCLES_V3.items():
                data = pd.read_csv(fn)
                dmg = {n: f["upstream" if ft in ("Electricity", "Hydrogen") else "tailpipe"] for n, ft in zip(data.name, data.fuel_type.str.strip())}
                tt = build_technology_table(data, rates, cfg.opt.sci_weights, ms, damage_factors=dmg)
                res, _, rec = paired_assessment(tt, pol, ms)
                t = res.technology.set_index("model")
                out[c] = dict(method=method, point=point, cycle=c, incremental_cost_bn=rec["incremental_cost_pv"] / 1e9,
                              fleet_sci_2039=rec["fleet_sci_policy"], top_sci=t["SCI_pre_transfer"].idxmax(),
                              ev_share_2039_pct=100 * t.at["EV", "share_target_year"])
            for c in out:
                out[c]["gap_vs_wltc_bn"] = out[c]["incremental_cost_bn"] - out["WLTC"]["incremental_cost_bn"]
                rows.append(out[c])
s7 = pd.DataFrame(rows); r4(s7).to_csv(OUT / "S7_damage_cost_bounds_wltc_policies.csv", index=False)
ref = pd.read_csv(RES / "rev3_fiscal_gap_fixed_policy" / "gap_multiseed_v3_main_final3.csv").set_index(["point", "cycle"])
chk = s7[s7.method == "defra_central"].set_index(["point", "cycle"])
assert (chk.gap_vs_wltc_bn - ref.loc[chk.index, "gap_fixed_policy_bn"]).abs().max() < 1e-6

# S8 TCE decomposition (USD/km, 2024), central factors, CO2 at USD 20/t without multiplier
ann = ms.annual_vkt * sum(1 / (1 + ms.discount_rate) ** y for y in range(ms.vehicle_life_years))
rows = []
for c, fn in CYCLES_V3.items():
    for x in pd.read_csv(fn).itertuples():
        s = "upstream" if x.fuel_type.strip() in ("Electricity", "Hydrogen") else "tailpipe"
        ff = DAMAGE_FACTORS_USD_PER_G[s]
        comp = dict(co2=x.co2_cost * x.co2_emissions, co=ff["co"] * x.co_emissions, nox=ff["nox"] * x.nox_emissions / 1000,
                    pm25=ff["pm25"] * x.pm25_emissions / 1000, sox=ff["sox"] * x.sox_emissions / 1000)
        tot = sum(comp.values())
        rows.append(dict(cycle=c, technology=x.name, damage_factor_set=s, **{f"{k}_usd_per_km": v for k, v in comp.items()},
                         total_usd_per_km=tot, tce_15yr_usd=tot * ann, **{f"{k}_share_pct": 100 * v / tot for k, v in comp.items()}))
s8 = pd.DataFrame(rows)
tt = build_technology_table(pd.read_csv(CYCLES_V3["WLTC"]), rates, cfg.opt.sci_weights, ms)
s8.round(6).to_csv(OUT / "S8_tce_decomposition.csv", index=False)

# S9 plotted WTW inventory (Figures 5-7)
pd.read_csv(FIG / "Fig5_7_WTW_values.csv").to_csv(OUT / "S9_WTW_inventory_figures5_7.csv", index=False)

# S10 parameter provenance
P = [
 ("Currency and price year", "constant 2024 USD", "-", "All prices and damage costs"),
 ("Real discount rate", 6, "% per year", "Screening rate; 4-10% in Table 10"),
 ("Ownership horizon", 15, "years", "TCO and TCE"),
 ("Policy horizon", "2025-2039", "years", "Present value to 2025; operating flows truncated at 2039"),
 ("Annual distance", 15000, "km/year", "All technologies and cycles"),
 ("New sales", 100000, "vehicles/year", "Market size"),
 ("Logit concentration lambda", 15, "-", "10-25 in Table 10"),
 ("Partial-adjustment rho", 0.9, "-", "0-0.95 in Table 10"),
 ("SCI steepness beta", 5, "-", "3-10 in Table 10; baseline car scores 0.5"),
 ("Insurance", "constant real", "USD/year", "No escalation factor"),
 ("CO2 value", 20, "USD 2024/t", "No multiplier (former 1.02 removed); 10-250 in Table S18"),
 ("Local pollutants", "Defra (2025) central", "USD/g", "Transferred with PPP GDP per capita, elasticity 0.8 (Table S6)"),
 ("Existing subsidy s_k", 0.95, "fraction", "Gasoline, CNG, LPG, electricity; 0 for hydrogen; price-gap basis; 0-0.95 in Table 10"),
 ("Gasoline reference price", 0.57, "USD/L", "Within Q1-Q3 2024 Mideast Gulf FOB averages (Argus Media, 2024)"),
 ("CNG reference price", 0.09, "USD/m3", "Model assumption"),
 ("LPG reference price", 0.57, "USD/L", "Model input; 0.31 USD/L (2024 Aramco CP) in Table 10"),
 ("Electricity reference price", 0.032, "USD/kWh", "Model assumption"),
 ("Hydrogen price", 14.0, "USD/kg", "Model assumption; unsubsidised"),
 ("Exchange rate", 600000, "IRR/USD", "Fixed conversion at early-2024 open-market level"),
 ("BEV battery", 41.5, "kWh", "Modelled pack (96 cells, 3.6 V, 120 Ah); reference car 44.9 kWh"),
 ("Hybrid battery", 1.62, "kWh", "Sonata Hybrid production pack; not replaced"),
 ("FCHEV battery", 1.6, "kWh", "NiMH, 245 V / 6.5 Ah; not replaced"),
 ("BEV battery replacement", "once at 160,000 km", "-", "Year 11 -> 2030 table point, 80 USD/kWh = 3,320 USD undiscounted"),
 ("Battery price table", "139 (2023), 113 (2025), 80 (2030), 71 (2050)", "USD/kWh", "2023: BloombergNEF (2023); other points model assumptions; nearest-year lookup"),
 ("Rebate cap / fee cap", "30% / 30%", "of price", "Scenario assumptions; fee caps 10-20% in Table S12"),
 ("Instrument bounds", "x1 0-50,000; x2 0-1; x3 0-20", "-", "NSGA-II decision space"),
 ("Hybrid charge correction", "280 (gasoline), 254 (CNG)", "g/kWh", "Assumed fuel-equivalence coefficients; FCHEV 50 g H2/kWh"),
 ("Electricity mix", "77.84 / 7.72 / 6.34 / 8.10", "% gas / diesel / fuel oil / other", "Jorli et al. (2017), Iranian year 1395"),
 ("Grid loss", 12, "%", "Iranian transmission and distribution loss used in Table S21"),
]
pd.DataFrame(P, columns=["parameter", "value", "unit", "source_or_interpretation"]).to_csv(OUT / "S10_parameter_provenance.csv", index=False)
print(s7[s7.point == "Maximum_Sustainability"].pivot_table(index="method", columns="cycle", values=["gap_vs_wltc_bn"]).round(3))
print(s7[s7.point == "Maximum_Sustainability"].pivot_table(index="method", columns="cycle", values="top_sci", aggfunc="first"))
print(sorted(p.name for p in OUT.glob("S[0-9]_*.csv")) + sorted(p.name for p in OUT.glob("S10_*.csv")))
