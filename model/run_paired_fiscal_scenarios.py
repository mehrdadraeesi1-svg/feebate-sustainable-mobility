"""Paired no-feebate / immediate subsidy-replacement fiscal assessment.

Preliminary Issue-1 analysis only: inherited SCI and rebate mechanics remain.
The policy replaces existing energy support with model-calculated support for
all included new cohorts. It does not represent gradual or economy-wide reform.
Buyer fees enter purchase TCO and are recorded once as actual receipts.
"""
import argparse
import json
from pathlib import Path
import pandas as pd
from config import CYCLES
from fleet_simulation import simulate_fleet_evolution_with_dual_feebate
from subsidy_reform_accounting import EnergyFlow, reconcile


def energy_records(data, simulation, start_year, end_year, annual_vkt, baseline_rates=None):
    fleet, support = simulation[1], simulation[2]
    inputs = data.set_index('model')
    applied = support.set_index(['year', 'model'])
    for cohort in fleet.itertuples(index=False):
        row = inputs.loc[cohort.model]
        growth = json.loads(row['fuel_increase_rate'])
        for year in range(cohort.year, end_year + 1):
            age = year - cohort.year
            quantity = (cohort.vehicles * annual_vkt / 100
                        * row['initial_fuel_consumption']
                        * (1 + growth[min(age, len(growth)-1)]))
            rate = (baseline_rates[cohort.model] if baseline_rates is not None
                    else applied.loc[(cohort.year, cohort.model), 'fuel_subsidy_fraction'])
            yield EnergyFlow(year, row['fuel_type'], quantity, row['fuel_price'],
                             rate if baseline_rates is not None else 0.0,
                             0.0 if baseline_rates is not None else rate)


def evaluate(data, rates, *, start_year=2025, end_year=2039,
             annual_vkt=15000, discount_rate=.06, policy=None):
    models = set(data['model'])
    if set(rates) != models or any(v is None for v in rates.values()):
        raise ValueError('Supply an explicit baseline subsidy fraction for every model')
    common = dict(start_year=start_year, end_year=end_year,
                  annual_vkt=annual_vkt, discount_rate=discount_rate,
                  feebate_mode='market')
    baseline = simulate_fleet_evolution_with_dual_feebate(
        data, **common, initial_subsidy_pivot=0, fuel_subsidy_pivot=0,
        penalty_rate=0, fixed_fuel_subsidies=rates)
    policy = policy or dict(initial_subsidy_pivot=30000,
                            fuel_subsidy_pivot=.5, penalty_rate=1.5)
    intervention = simulate_fleet_evolution_with_dual_feebate(data, **common, **policy)
    rebates = intervention[2].copy()
    # Recover undiscounted purchase-cohort transfers; reconcile discounts once.
    rebates['gross'] = rebates['initial_subsidy_per_vehicle_usd'] * rebates['vehicles']
    rebate_by_year = rebates.groupby('year')['gross'].sum().to_dict()
    fees = intervention[4].copy()
    fees['gross'] = fees['penalty_per_vehicle_usd'] * fees['vehicles']
    fee_by_year = fees.groupby('year')['gross'].sum().to_dict()
    baseline_energy = list(energy_records(data, baseline, start_year, end_year,
                                        annual_vkt, rates))
    policy_energy = list(energy_records(data, intervention, start_year, end_year,
                                      annual_vkt))
    rows = reconcile(baseline_energy, policy_energy, base_year=start_year,
                     end_year=end_year, discount_rate=discount_rate,
                     rebates_by_year=rebate_by_year, collected_fees_by_year=fee_by_year)
    identity = reconcile(baseline_energy, baseline_energy, base_year=start_year,
                         end_year=end_year, discount_rate=discount_rate)
    if any(row['incremental_cost_pv_usd'] != 0 for row in identity):
        raise AssertionError('Identical baseline comparison must equal zero')
    return pd.DataFrame(rows), baseline[1], intervention[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rates', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    rates = json.loads(args.rates.read_text(encoding='utf-8-sig'))
    here = Path(__file__).resolve().parent
    # Validate all rates before writing outputs or launching simulations.
    for filename in CYCLES.values():
        data = pd.read_csv(here / filename)
        if set(rates) != set(data['model']) or any(v is None for v in rates.values()):
            raise ValueError('Incomplete baseline rates; no numerical results generated')
    args.out.mkdir(parents=True, exist_ok=True)
    for cycle, filename in CYCLES.items():
        flows, baseline, policy = evaluate(pd.read_csv(here / filename), rates)
        flows.to_csv(args.out / f'{cycle}_paired_fiscal.csv', index=False)
        baseline.to_csv(args.out / f'{cycle}_baseline_sales.csv', index=False)
        policy.to_csv(args.out / f'{cycle}_policy_sales.csv', index=False)
    (args.out / 'ASSUMPTIONS.txt').write_text(
        'Preliminary Issue-1 assessment; inherited SCI and rebate design remain. '
        'Immediate replacement of existing support for evaluated new cohorts only. '
        'CSV prices are unsubsidized by author confirmation. '
        'Policy instruments: 30000, 0.5, 1.5; market pivot; Balanced weights. '
        'Buyer fees and rebates are separate; both use inherited annual schedules. '
        'Baseline fractions: ' + json.dumps(rates), encoding='utf-8')

if __name__ == '__main__':
    main()
