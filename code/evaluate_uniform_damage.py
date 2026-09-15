"""Evaluate a harmonized direct-damage TCE without changing production outputs."""

from pathlib import Path
import types

import pandas as pd

from car_model_optimized import Car
from fiscal_accounting import compute_net_cost_to_government
from fleet_simulation import simulate_fleet_evolution_with_dual_feebate


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "emission_cost_evaluation_lca_corrected"
CYCLES = {
    "WLTC": "vehicle_WLTC - sci.csv",
    "TDC-1": "vehicle_TDC-1 -sci.csv",
    "TDC-2": "vehicle_TDC-2 -sci.csv",
    "TDC-3": "vehicle_TDC-3 - sci.csv",
}
SCENARIOS = {
    "Balanced": (0.4, 0.4, 0.2),
    "Environment-Focused": (0.2, 0.7, 0.1),
}
POLICY = dict(
    initial_subsidy_pivot=8000.7,
    fuel_subsidy_pivot=0.8,
    penalty_rate=0.8,
    annual_new_vehicles=100000,
    start_year=2025,
    end_year=2039,
    feebate_mode="base",
)

# Defra 2025 damage costs (£/tonne). The central specification uses the
# national road-transport average for tailpipe NOx/PM2.5 and the national
# average for upstream emissions and SO2. Low/high are Defra's own bounds.
# CO is excluded because this damage-cost set does not monetize it.
DEFRA = {
    "low": {
        "tailpipe": dict(co=0.0, nox=2004, pm25=42305, sox=9158),
        "upstream": dict(co=0.0, nox=1671, pm25=40026, sox=9158),
    },
    "central": {
        "tailpipe": dict(co=0.0, nox=13631, pm25=121222, sox=26193),
        "upstream": dict(co=0.0, nox=10193, pm25=114411, sox=26193),
    },
    "high": {
        "tailpipe": dict(co=0.0, nox=46863, pm25=380527, sox=72022),
        "upstream": dict(co=0.0, nox=34546, pm25=371654, sox=72022),
    },
    "urban_big": {
        "tailpipe": dict(co=0.0, nox=17655, pm25=152869, sox=26193),
        "upstream": dict(co=0.0, nox=10193, pm25=114411, sox=26193),
    },
}

# Transparent benefit transfer to Iran following the EC Handbook:
# WTP_IRN = WTP_GBR * (GDPpc_PPP_IRN/GDPpc_PPP_GBR)^elasticity.
# Defra 2025 GBP are rebased to 2024 (ONS GDP deflator) and converted using
# the Bank of England 2024 annual-average USD/GBP rate.
GDP_PC_PPP_IRN_2024 = 18442.0
GDP_PC_PPP_GBR_2024 = 62839.5
GBP_TO_USD_2024 = 1.2783
DEFLATOR_2024_TO_2025 = 103.3 / 107.0
ELASTICITY = {"low": 0.9, "central": 0.8, "high": 0.7, "urban_big": 0.8}


def transferred_factors(case):
    multiplier = (
        DEFLATOR_2024_TO_2025
        * GBP_TO_USD_2024
        * (GDP_PC_PPP_IRN_2024 / GDP_PC_PPP_GBR_2024) ** ELASTICITY[case]
        / 1_000_000  # USD/tonne to USD/g
    )
    return {
        source: {pollutant: value * multiplier for pollutant, value in values.items()}
        for source, values in DEFRA[case].items()
    }


FACTORS = {f"defra_{case}": transferred_factors(case) for case in DEFRA}


def direct_tce_factory(factors):
    def calculate_tce(self, years, discount_rate, emission_increase_rate,
                      V_m3=None, population=None, exposure_hours=None, PPP_factor=None):
        flows = []
        # CSV inventory units are mixed as documented in the manuscript:
        # CO2 kg/km; CO g/km; NOx, PM2.5 and SOx mg/km.
        source = "upstream" if self.fuel_type in {"Electricity", "Hydrogen"} else "tailpipe"
        f = factors[source]
        for j in range(years):
            per_km = (
                self.co2_cost * self.co2_emissions * (1 + emission_increase_rate)
                + f["co"] * self.co_emissions
                + f["nox"] * self.nox_emissions / 1000
                + f["pm25"] * self.pm25_emissions / 1000
                + f["sox"] * self.sox_emissions / 1000
            )
            flows.append(per_km * self.annual_vkt / ((1 + discount_rate) ** j))
        cumulative = [0.0]
        for flow in flows:
            cumulative.append(cumulative[-1] + flow)
        return cumulative, flows
    return calculate_tce


def instantiate(row):
    return Car(
        name=row["name"], model=row["model"], price=row["price"],
        initial_fuel_consumption=row["initial_fuel_consumption"], fuel_price=row["fuel_price"],
        repair_percentage=row["repair_percentage"], co2_cost=row["co2_cost"],
        co2_emissions=row["co2_emissions"], nox_cost=row["nox_cost"],
        nox_emissions=row["nox_emissions"], co_cost=row["co_cost"],
        co_emissions=row["co_emissions"], pm25_cost=row["pm25_cost"],
        pm25_emissions=row["pm25_emissions"], sox_cost=row["sox_cost"],
        sox_emissions=row["sox_emissions"], battery_capacity=row["battery_capacity"],
        annual_vkt=row["annual_vkt"], maintenance_cost_per_km=row["maintenance_cost_per_km"],
        initial_subsidy=0, fuel_subsidy=0, fuel_increase_rate=row["fuel_increase_rate"],
        insurance_cost=row["insurance_cost"],
        displacment_battery_replace=row.get("displacment_battery_replace", 160000),
        fuel_type=row["fuel_type"],
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    original = Car.calculate_tce
    vehicle_rows, policy_rows = [], []
    try:
        for method, factors in FACTORS.items():
            Car.calculate_tce = direct_tce_factory(factors)
            for cycle, filename in CYCLES.items():
                vehicles = pd.read_csv(HERE / filename)
                for _, row in vehicles.iterrows():
                    car = instantiate(row)
                    tce, _ = car.calculate_tce(15, 0.06, 0.02)
                    vehicle_rows.append({
                        "method": method, "cycle": cycle, "model": car.model,
                        "tce_15yr_usd_per_vehicle": tce[-1],
                    })
                for scenario, weights in SCENARIOS.items():
                    _, fleet, subsidy, income, penalty = simulate_fleet_evolution_with_dual_feebate(
                        vehicles, sci_weights=weights, **POLICY
                    )
                    fiscal = compute_net_cost_to_government(subsidy, income, penalty)
                    final = fleet[fleet["year"] == 2039].copy()
                    final["share_pct"] = 100 * final["vehicles"] / final["vehicles"].sum()
                    final = final.sort_values("share_pct", ascending=False)
                    sci = (final["SCI"] * final["vehicles"]).sum() / final["vehicles"].sum()
                    policy_rows.append({
                        "method": method, "scenario": scenario, "cycle": cycle,
                        "fleet_weighted_SCI_2039": sci,
                        "net_government_cost_usd": fiscal["net_cost_usd"].sum(),
                        "dominant_1": final.iloc[0]["model"], "share_1_pct": final.iloc[0]["share_pct"],
                        "dominant_2": final.iloc[1]["model"], "share_2_pct": final.iloc[1]["share_pct"],
                    })
    finally:
        Car.calculate_tce = original

    vehicle_df = pd.DataFrame(vehicle_rows)
    policy_df = pd.DataFrame(policy_rows)
    vehicle_df.to_csv(OUT / "uniform_damage_vehicle_tce.csv", index=False)
    policy_df.to_csv(OUT / "uniform_damage_policy_scenarios.csv", index=False)
    factor_rows = []
    for method, sources in FACTORS.items():
        for source, values in sources.items():
            factor_rows.append({"method": method, "source": source, **values})
    pd.DataFrame(factor_rows).to_csv(OUT / "defra_transferred_factors_usd_per_g.csv", index=False)
    print(vehicle_df.to_string(index=False))
    print(policy_df.to_string(index=False))


if __name__ == "__main__":
    main()
