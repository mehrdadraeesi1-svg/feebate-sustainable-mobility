"""Issue 9. Reprice existing inventory under Defra location scenarios."""
from pathlib import Path

import pandas as pd

from car_model_optimized import DAMAGE_FACTORS_USD_PER_G
from config import CYCLES_V3, FrameworkConfig
from policy_model_v3 import (
    FeebatePolicy, MarketSettings, build_technology_table, load_rates, paired_assessment,
)
from rebuild_inventory_v3 import HYBRID_REF, SOURCE_COLUMNS, load_export

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
DEFRA = {
    "national": {"nox": 10193, "pm25": 114411},
    "inner_conurbation": {"nox": 28927, "pm25": 253612},
    "inner_london": {"nox": 71618, "pm25": 628530},
}
VARIANTS = {
    "multiseed_v3_main_final3": "fleet_average",
    "multiseed_v3_rebate_only_final3": "baseline_car",
}


def location_factors(data, cycle, scenario, export, symmetric=True):
    """Apply Defra location ratios to the GREET Urban/Total share of each vehicle.

    symmetric=True (default, revised): EV and FCHEV also use their GREET urban share
    (urban power-plant / hydrogen-supply emissions), so every technology is treated
    the same way.  symmetric=False reproduces the first version (EV/FCHEV national only).
    """
    factors, audit = {}, []
    national = DAMAGE_FACTORS_USD_PER_G["upstream"]
    for name in data["name"]:
        is_road = symmetric or name not in {"EV", "FCHEV"}
        factors[name] = national.copy()
        for key, label in (("nox", "NOx"), ("pm25", "PM2.5"), ("sox", "SOx")):
            reference = HYBRID_REF.get(name, name)
            source_cycle = "TDC-3" if name == "FCHEV" and cycle == "WLTC" else cycle
            column = SOURCE_COLUMNS[(reference, source_cycle)]
            total = export.at[f"{label} (kg)", column]
            urban = export.at[f"Urban {label} (kg)", column]
            share = urban / total if total > 0 else 0.0
            if not 0 <= share <= 1:
                raise ValueError(f"Invalid GREET urban share for {name}, {cycle}, {label}: {share}")
            applied_share = share if is_road and key in DEFRA[scenario] and scenario != "national" else 0.0
            multiplier = DEFRA[scenario][key] / DEFRA["national"][key] if key in DEFRA[scenario] else 1.0
            factors[name][key] *= 1 + applied_share * (multiplier - 1)
            audit.append({
                "scenario": scenario, "cycle": cycle, "vehicle": name, "pollutant": label,
                "greet_column": column, "greet_urban_share": share,
                "road_proxy_share": applied_share, "factor_usd_per_g": factors[name][key],
            })
    return factors, audit


def main():
    out = RESULTS / "rev3_defra_location"
    out.mkdir(exist_ok=True)
    export = load_export()
    rates = load_rates(ROOT / "baseline_subsidy_rates.json")
    cfg, ms = FrameworkConfig(), MarketSettings()
    summary, technology, audit = [], [], []
    tables = {}
    for cycle, path in CYCLES_V3.items():
        data = pd.read_csv(path)
        for scenario in ("baseline_r3", *DEFRA, *(f"{k}_combustion_only" for k in DEFRA if k != "national")):
            factors = None
            if scenario != "baseline_r3":
                base, sym = (scenario.replace("_combustion_only", ""), False) if scenario.endswith("_combustion_only") else (scenario, True)
                factors, records = location_factors(data, cycle, base, export, symmetric=sym)
                audit.extend(dict(r, scenario=scenario) for r in records)
            tables[scenario, cycle] = build_technology_table(
                data, rates, cfg.opt.sci_weights, ms, damage_factors=factors,
            )

    for variant, mode in VARIANTS.items():
        seeds = pd.read_csv(RESULTS / variant / "all_strategic_points_by_seed.csv")
        wltc = seeds.loc[seeds["cycle"] == "WLTC"]
        points = wltc.groupby("point")[["rebate_pivot", "fuel_pivot", "fee_rate"]].mean()
        for point, x in points.iterrows():
            policy = FeebatePolicy(
                x.rebate_pivot, x.fuel_pivot, x.fee_rate, fee_threshold_mode=mode,
                rebate_cap_share=cfg.opt.rebate_cap_share, fee_cap_share=cfg.opt.fee_cap_share,
            )
            for scenario in ("baseline_r3", *DEFRA, *(f"{k}_combustion_only" for k in DEFRA if k != "national")):
                wltc_cost = None
                for cycle in ("WLTC", *(c for c in CYCLES_V3 if c != "WLTC")):
                    result, _, rec = paired_assessment(tables[scenario, cycle], policy, ms)
                    cost = rec["incremental_cost_pv"] / 1e9
                    if cycle == "WLTC":
                        wltc_cost = cost
                    tech = result.technology
                    keys = dict(variant=variant, point=point, scenario=scenario, cycle=cycle)
                    summary.append(dict(
                        **keys, cost_bn=cost, gap_vs_wltc_bn=cost - wltc_cost,
                        fleet_sci=rec["fleet_sci_policy"],
                        top_sci_technology=tech.loc[tech["SCI_pre_transfer"].idxmax(), "model"],
                        ev_share_2039_pct=100 * tech.loc[tech["model"] == "EV", "share_target_year"].item(),
                    ))
                    technology.append(tech.assign(**keys))
    pd.DataFrame(summary).to_csv(out / "fixed_wltc_policy.csv", index=False)
    pd.concat(technology, ignore_index=True).to_csv(out / "technology_results.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "damage_factor_audit.csv", index=False)


if __name__ == "__main__":
    main()
