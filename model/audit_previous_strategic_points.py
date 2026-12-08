"""Re-evaluate the previously reported strategic points with corrected accounting."""

from pathlib import Path
import argparse

import pandas as pd

from fiscal_accounting import compute_net_cost_to_government
from fleet_simulation import simulate_fleet_evolution_with_dual_feebate


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent.parent / "rev" / "complete_package" / "04_final_figures" / "strategic_points_4cycles.csv"

CYCLE_FILES = {
    "WLTC": "vehicle_WLTC - sci.csv",
    "TDC-1": "vehicle_TDC-1 -sci.csv",
    "TDC-2": "vehicle_TDC-2 -sci.csv",
    "TDC-3": "vehicle_TDC-3 - sci.csv",
}


def fleet_weighted_sci(fleet, year=2039):
    target = fleet[fleet["year"] == year]
    return (target["SCI"] * target["vehicles"]).sum() / target["vehicles"].sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=HERE)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    previous = pd.read_csv(PREVIOUS)
    rows = []
    annual_tables = []

    for cycle, group in previous.groupby("cycle", sort=False):
        vehicles = pd.read_csv(HERE / CYCLE_FILES[cycle])
        for point in group.itertuples(index=False):
            _, fleet, subsidy, income, penalty = (
                simulate_fleet_evolution_with_dual_feebate(
                    vehicles,
                    initial_subsidy_pivot=float(point.init_pivot),
                    fuel_subsidy_pivot=float(point.fuel_pivot),
                    penalty_rate=float(point.penalty),
                )
            )
            fiscal = compute_net_cost_to_government(subsidy, income, penalty)
            corrected_cost = fiscal["net_cost_usd"].sum()
            corrected_sci = fleet_weighted_sci(fleet)
            rows.append({
                "cycle": cycle,
                "point": point.point,
                "previous_SCI": point.SCI,
                "corrected_fleet_weighted_SCI": corrected_sci,
                "previous_net_cost_usd": point.net_cost_usd,
                "corrected_net_cost_usd": corrected_cost,
                "fiscal_change_factor_abs": (
                    abs(corrected_cost) / abs(point.net_cost_usd)
                    if point.net_cost_usd != 0 else float("nan")
                ),
                "init_pivot": point.init_pivot,
                "fuel_pivot": point.fuel_pivot,
                "penalty": point.penalty,
            })
            if point.point == "Maximum_Sustainability":
                detail = fiscal.copy()
                detail.insert(0, "cycle", cycle)
                detail.insert(1, "point", point.point)
                annual_tables.append(detail)

    result = pd.DataFrame(rows)
    result.to_csv(args.out_dir / "corrected_strategic_point_reconciliation.csv", index=False)
    pd.concat(annual_tables, ignore_index=True).to_csv(
        args.out_dir / "corrected_max_sustainability_annual_flows.csv", index=False
    )
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
