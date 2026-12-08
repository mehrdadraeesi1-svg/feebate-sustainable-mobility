"""Issue 7: TDC-3 recording-gap sensitivity (gap 531-705 s removed instead of filled with standstill).

Main results keep the GPS trace as recorded (gap = standstill). This supplementary case uses
AMESim reruns on tehran1_nogap_vel_vs_time.data (1752 s, same 16.03 km) for both hybrids and the EV.
Conventional cars (models not in the project folder): idle fuel over 173 s estimated at
0.6-0.8 L/h gasoline-equivalent -> -2.4 % to -3.1 % of TDC-3 fuel; the central -2.75 % is used.
Outputs: ../results/rev3_tdc3_nogap/
"""
from pathlib import Path
import pandas as pd
from config import CYCLES_V3
from policy_model_v3 import FeebatePolicy, MarketSettings, build_technology_table, paired_assessment, load_rates
from run_rev3_fixed_policy import WEIGHTS, POLICY

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "rev3_tdc3_nogap"
NOGAP_FC = {"HEV": 3.952, "HEV_CNG": 3.753}                       # J1711-corrected AMESim reruns
EV_RATIO = 1.8450 / 1.8449                                          # net battery energy, no-gap / gap
FCHEV_RATIO = 736.2 / 740.8   # Mirai 2017 model, SOC-corrected: no-gap vs recorded (-0.6 %)
# Conventional reruns (AMESim, TDC-3 no-gap, 30 Nov 2026): idle 0.138 g/s x 172 s = 23.8 g removed.
# CNG 894.6 g, LPG 839.4 g (both run). Gasoline: no no-gap run saved; same idle-based estimate on the
# 899.7 g implied by the inventory. CNG cross-check against the inventory value: -2.7 %.
CONV_FACTOR = {"ICE_CNG": 894.6 / (894.6 + 23.8),   # -2.59 %
               "LPG":     839.4 / (839.4 + 23.8),   # -2.76 %
               "ICE":     1 - 23.8 / 899.7}         # -2.65 % (estimate, no run)
PATHWAY = {"ICE": "Gasoline", "ICE_CNG": "CNG", "LPG": "LPG", "HEV": "Gasoline", "HEV_CNG": "CNG"}
TARGETS = ["co2_emissions", "co_emissions", "nox_emissions", "pm25_emissions", "sox_emissions"]


def nogap_table(d, fits):
    d = d.copy()
    for i, r in d.iterrows():
        m = r["model"]
        if m in NOGAP_FC: fc = NOGAP_FC[m]
        elif m in ("ICE", "ICE_CNG", "LPG"): fc = r["initial_fuel_consumption"] * CONV_FACTOR[m]
        elif m == "EV": fc = r["initial_fuel_consumption"] * EV_RATIO
        elif m == "FCHEV": fc = r["initial_fuel_consumption"] * FCHEV_RATIO
        else: continue
        scale = fc / r["initial_fuel_consumption"]
        d.at[i, "initial_fuel_consumption"] = fc
        for t in TARGETS:
            if m in PATHWAY:
                A, B = fits.loc[(PATHWAY[m], t), ["intercept_A", "slope_B"]]; d.at[i, t] = A + B * fc
            else:
                d.at[i, t] = r[t] * scale
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rates = load_rates(HERE.parent / "baseline_subsidy_rates.json"); ms = MarketSettings()
    fits = pd.read_csv(HERE / "inventory_v3" / "fit_diagnostics.csv").set_index(["pathway", "target"])
    base = pd.read_csv(CYCLES_V3["TDC-3"]); rows = []
    for case, d in (("recorded (gap = standstill)", base), ("gap removed", nogap_table(base, fits))):
        d.to_csv(OUT / f"vehicle_TDC-3_{'main' if case.startswith('rec') else 'nogap'}.csv", index=False)
        for scen, w in WEIGHTS.items():
            tt = build_technology_table(d, rates, w, ms)
            pol, _, rec = paired_assessment(tt, POLICY, ms)
            tech = pol.technology.set_index("model"); sh = tech["share_target_year"].sort_values(ascending=False)
            rows.append({"case": case, "scenario": scen, "rank1_SCI": tech["SCI_pre_transfer"].idxmax(),
                         "top_share": sh.index[0], "top_share_pct": 100 * sh.iloc[0],
                         "second": sh.index[1], "incremental_cost_bn": rec["incremental_cost_pv"] / 1e9,
                         **{f"SCI_{m}": tech.loc[m, "SCI_pre_transfer"] for m in tech.index}})
    r = pd.DataFrame(rows); r.to_csv(OUT / "tdc3_nogap_fixed_policy.csv", index=False)
    pd.set_option("display.width", 250)
    print(r[["case", "scenario", "rank1_SCI", "top_share", "top_share_pct", "second", "incremental_cost_bn",
             "SCI_ICE_CNG", "SCI_HEV_CNG", "SCI_EV"]].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
