"""One-sided hybrid fuel-use sensitivity from the Argonne validation (Reviewer 3, Issue 5).

Validation (charge-corrected) showed the t3_sonata model under-predicts slow urban
fuel use: JC08 (~24 km/h) -11.8%, UDDS (~31 km/h) -4.9 to -6.1%, LA92 -4.8%.
Mapping by mean speed: TDC-2 -> +12%, TDC-1 and TDC-3 -> +6%, WLTC -> 0.
Both hybrids are scaled; their inventory follows A + B*FC of the same-fuel pathway.
Outputs: ../results/rev3_hev_sensitivity/
"""
from pathlib import Path
import pandas as pd
from policy_model_v3 import FeebatePolicy, MarketSettings, build_technology_table, paired_assessment, load_rates
from run_rev3_fixed_policy import WEIGHTS, POLICY, INVENTORY_V3

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "rev3_hev_sensitivity"
UPLIFT = {"WLTC": 0.0, "TDC-1": 0.06, "TDC-2": 0.12, "TDC-3": 0.06}
PATHWAY = {"HEV": "Gasoline", "HEV_CNG": "CNG"}
TARGETS = ["co2_emissions", "co_emissions", "nox_emissions", "pm25_emissions", "sox_emissions"]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rates = load_rates(HERE.parent / "baseline_subsidy_rates.json")
    fits = pd.read_csv(HERE / "inventory_v3" / "fit_diagnostics.csv").set_index(["pathway", "target"])
    ms = MarketSettings(); rows = []
    for case in ("central", "hev_uplift"):
        for scen, w in WEIGHTS.items():
            for cyc, fn in INVENTORY_V3.items():
                d = pd.read_csv(HERE / fn)
                if case == "hev_uplift":
                    for i, r in d.iterrows():
                        if r["model"] in PATHWAY:
                            fc = r["initial_fuel_consumption"] * (1 + UPLIFT[cyc])
                            d.at[i, "initial_fuel_consumption"] = fc
                            for t in TARGETS:
                                A, B = fits.loc[(PATHWAY[r["model"]], t), ["intercept_A", "slope_B"]]
                                d.at[i, t] = A + B * fc
                tt = build_technology_table(d, rates, w, ms)
                pol, base, rec = paired_assessment(tt, POLICY, ms)
                tech = pol.technology.set_index("model")
                top = tech["share_target_year"].sort_values(ascending=False)
                rows.append({"case": case, "scenario": scen, "cycle": cyc, "uplift": UPLIFT[cyc] if case != "central" else 0,
                             "top": top.index[0], "top_share_pct": 100 * top.iloc[0],
                             "second": top.index[1], "second_share_pct": 100 * top.iloc[1],
                             "highest_SCI": tech["SCI_pre_transfer"].idxmax(),
                             "SCI_HEV": tech.loc["HEV", "SCI_pre_transfer"], "SCI_HEV_CNG": tech.loc["HEV_CNG", "SCI_pre_transfer"],
                             "SCI_ICE_CNG": tech.loc["ICE_CNG", "SCI_pre_transfer"],
                             "incremental_cost_bn": rec["incremental_cost_pv"] / 1e9,
                             "fleet_sci_policy": rec["fleet_sci_policy"]})
    r = pd.DataFrame(rows); r.to_csv(OUT / "hev_sensitivity.csv", index=False)
    piv = r.pivot_table(index=["scenario", "cycle"], columns="case",
                        values=["top", "incremental_cost_bn", "SCI_HEV_CNG", "SCI_ICE_CNG"], aggfunc="first")
    pd.set_option("display.width", 250); print(piv.to_string())


if __name__ == "__main__":
    main()
