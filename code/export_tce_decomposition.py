"""Export the reviewer-requested per-kilometre TCE decomposition."""

from pathlib import Path

import pandas as pd

from car_model_optimized import DAMAGE_FACTORS_USD_PER_G


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "tables_lca_corrected"
CYCLES = {
    "WLTC": "vehicle_WLTC - sci.csv",
    "TDC-1": "vehicle_TDC-1 -sci.csv",
    "TDC-2": "vehicle_TDC-2 -sci.csv",
    "TDC-3": "vehicle_TDC-3 - sci.csv",
}
DISCOUNT_RATE = 0.06
YEARS = 15
EMISSION_INCREASE_RATE = 0.02


def main():
    rows = []
    annuity_distance = 16000 * sum(
        1 / (1 + DISCOUNT_RATE) ** year for year in range(YEARS)
    )
    for cycle, filename in CYCLES.items():
        for vehicle in pd.read_csv(HERE / filename).itertuples(index=False):
            source = (
                "upstream"
                if vehicle.fuel_type.strip() in {"Electricity", "Hydrogen"}
                else "tailpipe"
            )
            factors = DAMAGE_FACTORS_USD_PER_G[source]
            components = {
                "co2_cost_usd_per_km": (
                    vehicle.co2_cost * vehicle.co2_emissions
                    * (1 + EMISSION_INCREASE_RATE)
                ),
                "co_cost_usd_per_km": factors["co"] * vehicle.co_emissions,
                "nox_cost_usd_per_km": (
                    factors["nox"] * vehicle.nox_emissions / 1000
                ),
                "pm25_cost_usd_per_km": (
                    factors["pm25"] * vehicle.pm25_emissions / 1000
                ),
                "sox_cost_usd_per_km": (
                    factors["sox"] * vehicle.sox_emissions / 1000
                ),
            }
            total = sum(components.values())
            rows.append({
                "cycle": cycle,
                "vehicle": vehicle.name,
                "inventory_boundary": "WTW",
                "damage_factor_location": source,
                **components,
                "total_cost_usd_per_km": total,
                "discounted_15yr_tce_usd_per_vehicle": total * annuity_distance,
            })
    output = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUT / "tce_decomposition_by_vehicle_cycle.csv", index=False)
    print(output.to_string(index=False))


if __name__ == "__main__":
    main()
