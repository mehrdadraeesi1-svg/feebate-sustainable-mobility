"""Build a stage-resolved GREET1 operating inventory for the four R3 cycles."""
from pathlib import Path

import openpyxl
import pandas as pd

from car_model_optimized import DAMAGE_FACTORS_USD_PER_G
from config import CYCLES_V3, FrameworkConfig
from policy_model_v3 import FeebatePolicy, MarketSettings, build_technology_table, load_rates, paired_assessment
from run_rev3_defra_location import DEFRA, VARIANTS

ROOT = Path(__file__).resolve().parents[1]
BOOK = ROOT.parents[1] / "GREET" / "R&D GREET2025_Rev1" / "R&D GREET1_2025_Rev1.xlsm"
RESULTS = ROOT / "results"
OUT = RESULTS / "rev3_greet1_stage_inventory"
PATHWAYS = {
    "Gasoline": 43, "CNG": 163, "LPG": 225, "Gasoline HEV": 1065,
    "CNG HEV": 1185, "EV": 2089, "FCHEV": 2119,
}
POLLUTANTS = {
    "co2": ("CO2 (w/ C in VOC & CO)", 221, 0.001),
    "co": ("CO: Total", 211, 1),
    "nox": ("NOx: Total", 212, 1000),
    "pm25": ("PM2.5: Total", 214, 1000),
    "sox": ("SOx: Total", 215, 1000),
}
MI_TO_KM = 1.609344
BTU_TO_MJ = 0.00105505585262
IRAN_LOSS = 0.12
# Normalize the documented thermal split to the documented 91.9% fossil share.
GAS = 0.919 * 71.54 / (71.54 + 7.09 + 5.83)
OIL = 0.919 - GAS


def rebuild():
    w = openpyxl.load_workbook(BOOK, read_only=True, data_only=True)
    try:
        result = list(w["Results"].iter_rows(max_row=2150, max_col=10, values_only=True))
        assert result[9][4] == "g" and result[10][4] == "mile"
        assert result[9][9] == "g" and result[43][5].endswith("g/mmBtu")
        electric = list(w["Electric"].iter_rows(max_row=222, max_col=15, values_only=True))
        assert "wall outlets" in electric[199][0]
        grid_loss = electric[100][3]
        specs = list(w["Fuel_Specs"].iter_rows(max_row=36, max_col=5, values_only=True))
    finally:
        w.close()
    lpg_mj_l = specs[35][2] * BTU_TO_MJ / 3.785411784
    energy_per_unit = {
        "Gasoline": 43.087 * 0.7503, "Gasoline HEV": 43.087 * 0.7503,
        "CNG": 47.5 * 0.734, "CNG HEV": 47.5 * 0.734,
        "LPG": lpg_mj_l, "FCHEV": 0.120, "EV": 3.6,
    }
    grid_scale = (1 - grid_loss) / (1 - IRAN_LOSS)
    tables, audit, grid_audit = {}, [], []
    for cycle, filename in CYCLES_V3.items():
        data = pd.read_csv(filename)
        for idx, row in data.iterrows():
            name = row["name"]
            header = PATHWAYS[name]
            title = result[header - 1][0]
            assert result[header + 1][1:5] == ("Feedstock", "Fuel", "Vehicle Operation", "Total")
            block = {r[0].strip(): (num, r) for num, r in enumerate(
                result[header + 2:header + 29], header + 3) if isinstance(r[0], str)}
            mj_per_km = row["initial_fuel_consumption"] * energy_per_unit[name] / 100
            mmbtu_per_km = mj_per_km / (1e6 * BTU_TO_MJ)
            for key, (label, grid_row, model_units_per_g) in POLLUTANTS.items():
                source_row, values = block[label]
                a, b = (values[c] * mmbtu_per_km for c in (5, 6))
                traffic = values[7] * mmbtu_per_km if key in {"co2", "sox"} else values[3] / MI_TO_KM
                source = f"Results!F{source_row}:H{source_row}"
                if key not in {"co2", "sox"}:
                    source += f"; road Results!D{source_row}"
                if name == "EV":
                    e = electric[grid_row - 1]
                    # Both GREET factors are at the outlet. Replace the GREET loss basis once.
                    af, bf = ((OIL * e[j] + GAS * e[j + 4]) * grid_scale for j in (9, 10))
                    a, b = af * mmbtu_per_km, bf * mmbtu_per_km
                    source = f"Electric!J{grid_row}:K{grid_row},N{grid_row}:O{grid_row}; road Results!D{source_row}"
                    if cycle == "WLTC":
                        grid_audit.append(dict(pollutant=key, feedstock_g_per_kwh=af * 3.6 / (1e6 * BTU_TO_MJ),
                                               generation_g_per_kwh=bf * 3.6 / (1e6 * BTU_TO_MJ),
                                               gas_share=GAS, oil_proxy_share=OIL, other_share=0.081,
                                               inlet_loss=grid_loss, outlet_loss=IRAN_LOSS))
                total = a + b + traffic
                old = row[f"{key}_emissions"] / model_units_per_g
                data.at[idx, f"{key}_emissions"] = total * model_units_per_g
                audit.append(dict(cycle=cycle, vehicle=name, pollutant=key, pathway=title,
                                  source_cells=source, energy_MJ_per_km=mj_per_km,
                                  feedstock_g_km=a, fuel_supply_g_km=b, road_g_km=traffic,
                                  total_g_km=total, previous_r3_g_km=old))
        tables[cycle] = data
    return tables, pd.DataFrame(audit), pd.DataFrame(grid_audit)


def run_defra(tables, audit):
    rates = load_rates(ROOT / "baseline_subsidy_rates.json")
    cfg, ms = FrameworkConfig(), MarketSettings()
    road = audit.set_index(["cycle", "vehicle", "pollutant"])
    national = DAMAGE_FACTORS_USD_PER_G["upstream"]
    tech_tables, rows, adjustments = {}, [], []
    for cycle, data in tables.items():
        for scenario, rates_gbp in DEFRA.items():
            factors = {}
            for name in data["name"]:
                factors[name] = national.copy()
                for pollutant in rates_gbp:
                    item = road.loc[(cycle, name, pollutant)]
                    share = item.road_g_km / item.total_g_km if item.total_g_km else 0.0
                    assert 0 <= share <= 1
                    ratio = rates_gbp[pollutant] / DEFRA["national"][pollutant]
                    factors[name][pollutant] *= 1 + share * (ratio - 1)
                    adjustments.append(dict(cycle=cycle, vehicle=name, pollutant=pollutant,
                                            scenario=scenario, road_share=share,
                                            factor_usd_per_g=factors[name][pollutant]))
            tech_tables[scenario, cycle] = build_technology_table(
                data, rates, cfg.opt.sci_weights, ms, damage_factors=factors,
            )
    for variant, mode in VARIANTS.items():
        seeds = pd.read_csv(RESULTS / variant / "all_strategic_points_by_seed.csv")
        points = seeds.loc[seeds["cycle"] == "WLTC"].groupby("point")[["rebate_pivot", "fuel_pivot", "fee_rate"]].mean()
        for point, x in points.iterrows():
            policy = FeebatePolicy(x.rebate_pivot, x.fuel_pivot, x.fee_rate, fee_threshold_mode=mode,
                                   rebate_cap_share=cfg.opt.rebate_cap_share, fee_cap_share=cfg.opt.fee_cap_share)
            for scenario in DEFRA:
                ref = None
                for cycle in ("WLTC", "TDC-1", "TDC-2", "TDC-3"):
                    result, _, rec = paired_assessment(tech_tables[scenario, cycle], policy, ms)
                    cost = rec["incremental_cost_pv"] / 1e9
                    if cycle == "WLTC":
                        ref = cost
                    t = result.technology
                    rows.append(dict(variant=variant, point=point, scenario=scenario, cycle=cycle,
                                     cost_bn=cost, gap_vs_wltc_bn=cost - ref, fleet_sci=rec["fleet_sci_policy"],
                                     top_sci_technology=t.loc[t["SCI_pre_transfer"].idxmax(), "model"]))
    return pd.DataFrame(rows), pd.DataFrame(adjustments)


def main():
    tables, audit, grid = rebuild()
    assert len(audit) == 140 and not audit.duplicated(["cycle", "vehicle", "pollutant"]).any()
    assert audit.total_g_km.notna().all() and (audit.total_g_km >= 0).all()
    policy, factors = run_defra(tables, audit)
    assert len(policy) == 72
    OUT.mkdir(exist_ok=True)
    for cycle, data in tables.items():
        data.to_csv(OUT / f"vehicle_{cycle}.csv", index=False)
    for name, frame in (
        ("stage_emissions", audit), ("iran_grid_proxy", grid),
        ("fixed_wltc_policy", policy), ("defra_factors", factors),
    ):
        frame.to_csv(OUT / f"{name}.csv", index=False)


if __name__ == "__main__":
    main()
