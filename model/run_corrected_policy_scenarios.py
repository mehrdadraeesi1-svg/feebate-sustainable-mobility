"""Reproduce Tables 5–7 with corrected cohort-scaled fiscal accounting."""

from pathlib import Path

import pandas as pd

from fiscal_accounting import compute_net_cost_to_government
from fleet_simulation import simulate_fleet_evolution_with_dual_feebate


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "scenario_results_lca_corrected"

CYCLES = {
    "WLTC": "vehicle_WLTC - sci.csv",
    "TDC-1": "vehicle_TDC-1 -sci.csv",
    "TDC-2": "vehicle_TDC-2 -sci.csv",
    "TDC-3": "vehicle_TDC-3 - sci.csv",
}
SCENARIOS = {
    "Balanced": (0.4, 0.4, 0.2),
    "Economy-Focused": (0.7, 0.2, 0.1),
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


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary, reconciliation = [], []
    for scenario, weights in SCENARIOS.items():
        for cycle, filename in CYCLES.items():
            vehicles = pd.read_csv(HERE / filename)
            _, fleet, subsidy, income, penalty = simulate_fleet_evolution_with_dual_feebate(
                vehicles, sci_weights=weights, **POLICY
            )
            fiscal = compute_net_cost_to_government(subsidy, income, penalty)
            final = fleet[fleet["year"] == 2039].copy()
            final["share_pct"] = 100 * final["vehicles"] / final["vehicles"].sum()
            final = final.sort_values("share_pct", ascending=False)
            sci = (final["SCI"] * final["vehicles"]).sum() / final["vehicles"].sum()
            summary.append({
                "scenario": scenario,
                "cycle": cycle,
                "dominant_technology_1": final.iloc[0]["model"],
                "share_1_pct": final.iloc[0]["share_pct"],
                "dominant_technology_2": final.iloc[1]["model"],
                "share_2_pct": final.iloc[1]["share_pct"],
                "fleet_weighted_SCI_2039": sci,
                "net_government_cost_usd": fiscal["net_cost_usd"].sum(),
            })
            totals = fiscal.select_dtypes("number").sum()
            reconciliation.append({
                "scenario": scenario,
                "cycle": cycle,
                "initial_rebates_usd": totals["total_initial_rebates_usd"],
                "fuel_subsidy_outlay_usd": totals["total_fuel_subsidy_outlay_usd"],
                "avoided_baseline_fuel_subsidy_usd": totals["total_avoided_fuel_subsidy_usd"],
                "penalty_revenue_usd": totals["total_penalty_usd"],
                "net_government_cost_usd": totals["net_cost_usd"],
            })
    summary_df = pd.DataFrame(summary)
    recon_df = pd.DataFrame(reconciliation)
    summary_df.to_csv(OUT / "policy_scenarios_corrected.csv", index=False)
    recon_df.to_csv(OUT / "policy_scenarios_fiscal_reconciliation.csv", index=False)
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
