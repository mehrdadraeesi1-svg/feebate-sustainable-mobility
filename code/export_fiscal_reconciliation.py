"""Export auditable fiscal-flow reconciliation for representative multiseed solutions."""

from pathlib import Path
import argparse

import pandas as pd

from fiscal_accounting import compute_net_cost_to_government
from fleet_simulation import simulate_fleet_evolution_with_dual_feebate


HERE = Path(__file__).resolve().parent
DEFAULT_RESULTS = HERE.parent / "multiseed_results"

CYCLE_FILES = {
    "WLTC": "vehicle_WLTC - sci.csv",
    "TDC-1": "vehicle_TDC-1 -sci.csv",
    "TDC-2": "vehicle_TDC-2 -sci.csv",
    "TDC-3": "vehicle_TDC-3 - sci.csv",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    args = parser.parse_args()
    results = args.results.resolve()
    strategic = pd.read_csv(results / "all_strategic_points_by_seed.csv")
    maxima = strategic[strategic["point"] == "Maximum_Sustainability"].copy()
    rows, annual = [], []

    for cycle, group in maxima.groupby("cycle", sort=False):
        mean_cost = group["net_cost_usd"].mean()
        representative = group.loc[(group["net_cost_usd"] - mean_cost).abs().idxmin()]
        vehicles = pd.read_csv(HERE / CYCLE_FILES[cycle])
        _, fleet, subsidy, income, penalty = simulate_fleet_evolution_with_dual_feebate(
            vehicles,
            initial_subsidy_pivot=float(representative["initial_subsidy_pivot"]),
            fuel_subsidy_pivot=float(representative["fuel_subsidy_pivot"]),
            penalty_rate=float(representative["penalty_rate"]),
            feebate_mode="market",
        )
        fiscal = compute_net_cost_to_government(subsidy, income, penalty)
        fiscal.insert(0, "cycle", cycle)
        fiscal.insert(1, "representative_seed", int(representative["seed"]))
        annual.append(fiscal)
        totals = fiscal.select_dtypes("number").sum()
        rows.append({
            "cycle": cycle,
            "representative_seed": int(representative["seed"]),
            "SCI": float(representative["SCI"]),
            "initial_subsidy_pivot": float(representative["initial_subsidy_pivot"]),
            "fuel_subsidy_pivot": float(representative["fuel_subsidy_pivot"]),
            "penalty_rate": float(representative["penalty_rate"]),
            "initial_rebates_usd": totals["total_initial_rebates_usd"],
            "fuel_subsidy_outlay_usd": totals["total_fuel_subsidy_outlay_usd"],
            "avoided_baseline_fuel_subsidy_usd": totals["total_avoided_fuel_subsidy_usd"],
            "penalty_revenue_usd": totals["total_penalty_usd"],
            "net_government_cost_usd": totals["net_cost_usd"],
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(results / "max_sustainability_fiscal_reconciliation.csv", index=False)
    pd.concat(annual, ignore_index=True).to_csv(
        results / "max_sustainability_fiscal_reconciliation_annual.csv", index=False
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
