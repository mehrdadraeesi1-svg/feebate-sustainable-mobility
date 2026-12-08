"""Table 10 one-way sensitivities using the locally adapted R3 inventory."""
from dataclasses import replace
from pathlib import Path

import pandas as pd

from config import CYCLES_V3, FrameworkConfig
from policy_model_v3 import (
    FeebatePolicy, MarketSettings, build_technology_table, load_rates, paired_assessment,
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VARIANT = "multiseed_v3_main_final3"
POINT = "Maximum_Sustainability"
SWEEPS = {
    "discount_rate": (0.04, 0.06, 0.08, 0.10),
    "beta_sci": (3, 5, 7, 10),
    "carbon_usd_t": (10, 20, 35, 50, 75, 100, 125, 150, 190, 230, 250),
    "lambda_logit": (10, 15, 20, 25),
    "adjustment_rho": (0.0, 0.5, 0.9, 0.95),
    "fossil_price_multiplier": (1.0, 1.25, 1.5, 2.0),
    "existing_subsidy_rate": (0.0, 0.80, 0.90, 0.95),
    "grid_renewable_share": (0.081, 0.20, 0.35, 0.50),
    "lpg_reference_price": (0.57, 0.31),        # USD/L; 0.31 = 2024 Aramco CP (~605 USD/t) at 0.51 kg/L
}
MS_FIELDS = {"discount_rate", "beta_sci", "lambda_logit", "adjustment_rho"}
FOSSIL = {"Gasoline", "CNG", "LPG"}           # fuel_type values priced at fossil-fuel prices
BASE_RENEWABLE = 0.081                         # 2022 grid; EV upstream scaled by the fossil share


def adjust_inventory(data, parameter, value):
    """Return the vehicle table for one sensitivity case (copies; never edits the inventory)."""
    d = data.copy()
    if parameter == "carbon_usd_t":
        d["co2_cost"] = value / 1000
    elif parameter == "fossil_price_multiplier":
        m = d["fuel_type"].isin(FOSSIL)
        d.loc[m, "fuel_price"] = d.loc[m, "fuel_price"] * value
    elif parameter == "lpg_reference_price":
        m = d["name"] == "LPG"
        assert m.sum() == 1
        d.loc[m, "fuel_price"] = value
    elif parameter == "grid_renewable_share":
        m = d["fuel_type"] == "Electricity"
        k = (1 - value) / (1 - BASE_RENEWABLE)
        for col in ("co2_emissions", "co_emissions", "nox_emissions", "pm25_emissions", "sox_emissions"):
            d.loc[m, col] = d.loc[m, col] * k
    return d


def case_rates(rates, parameter, value):
    if parameter != "existing_subsidy_rate":
        return rates
    return {k: (0.0 if k == "FCHEV" else value) for k in rates}


def main():
    cfg, baseline = FrameworkConfig(), MarketSettings()
    rates = load_rates(ROOT / "baseline_subsidy_rates.json")
    seeds = pd.read_csv(RESULTS / VARIANT / "all_strategic_points_by_seed.csv")
    wltc = seeds.loc[(seeds["cycle"] == "WLTC") & (seeds["point"] == POINT)]
    assert len(wltc) == 5
    pivot = wltc[["rebate_pivot", "fuel_pivot", "fee_rate"]].mean()
    policy = FeebatePolicy(*pivot, rebate_cap_share=cfg.opt.rebate_cap_share,
                           fee_cap_share=cfg.opt.fee_cap_share, fee_threshold_mode="fleet_average")
    tables = {cycle: pd.read_csv(path) for cycle, path in CYCLES_V3.items()}
    rows = []
    scenarios = [("driving_cycle", "matched_settings")]
    scenarios.extend((parameter, value) for parameter, values in SWEEPS.items() for value in values)
    for parameter, value in scenarios:
        ms = replace(baseline, **{parameter: value}) if parameter in MS_FIELDS else baseline
        r_case = case_rates(rates, parameter, value)
        outcomes = []
        for cycle, original in tables.items():
            data = adjust_inventory(original, parameter, value)
            tt = build_technology_table(data, r_case, cfg.opt.sci_weights, ms)
            result, _, rec = paired_assessment(tt, policy, ms)
            tech = result.technology.set_index("model")
            outcomes.append(dict(
                parameter=parameter, value=cycle if parameter == "driving_cycle" else value,
                cycle=cycle, fleet_sci_2039=rec["fleet_sci_policy"],
                incremental_cost_bn=rec["incremental_cost_pv"] / 1e9,
                top_pre_transfer_sci=tech["SCI_pre_transfer"].idxmax(),
                top_sales_share=tech["share_target_year"].idxmax(),
                ev_sales_share_pct=100 * tech.at["EV", "share_target_year"],
                lpg_sales_share_pct=100 * tech.at["LPG", "share_target_year"],
            ))
        reference = next(row for row in outcomes if row["cycle"] == "WLTC")
        for row in outcomes:
            row["gap_vs_wltc_bn"] = row["incremental_cost_bn"] - reference["incremental_cost_bn"]
            row["sci_delta_vs_wltc"] = row["fleet_sci_2039"] - reference["fleet_sci_2039"]
        rows.extend(outcomes)
    frame = pd.DataFrame(rows)
    reference = pd.read_csv(RESULTS / "rev3_fiscal_gap_fixed_policy" / f"gap_{VARIANT}.csv")
    reference = reference.loc[reference["point"] == POINT].set_index("cycle")["gap_fixed_policy_bn"]
    for row in frame.loc[frame["parameter"] == "driving_cycle"].itertuples():
        assert abs(row.gap_vs_wltc_bn - reference.at[row.cycle]) < 1e-10
    assert len(frame) == 4 * (1 + sum(len(v) for v in SWEEPS.values()))
    out = RESULTS / "rev3_table10"
    out.mkdir(exist_ok=True)
    frame.to_csv(out / "table10_sensitivities.csv", index=False)
    print(frame.loc[(frame["cycle"] == "TDC-2") | (frame["parameter"] == "driving_cycle")].to_string(index=False))


if __name__ == "__main__":
    main()
