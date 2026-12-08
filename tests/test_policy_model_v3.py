"""Acceptance tests for the revision-3 policy model (Reviewer 3, Issues 1-3)."""
import json
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'model'))
from policy_model_v3 import (FeebatePolicy, MarketSettings, build_technology_table,
                             paired_assessment, simulate)
from subsidy_reform_accounting import EnergyFlow, reconcile

RATES = json.loads((ROOT / 'baseline_subsidy_rates.json').read_text(encoding='utf-8-sig'))
CYCLE_FILES = ['vehicle_WLTC - sci.csv', 'vehicle_TDC-1 -sci.csv',
               'vehicle_TDC-2 -sci.csv', 'vehicle_TDC-3 - sci.csv']
ACTIVE = FeebatePolicy(rebate_pivot=30000, fuel_pivot=0.5, fee_rate=1.5)


def table(name='vehicle_TDC-2 -sci.csv', rates=RATES, weights=(0.4, 0.4, 0.2)):
    return build_technology_table(pd.read_csv(ROOT / 'model' / name), rates, weights)


class NullPolicy(unittest.TestCase):
    def test_zero_instruments_give_zero_incremental_cost_all_cycles(self):
        for name in CYCLE_FILES:
            pol, base, rec = paired_assessment(table(name), FeebatePolicy())
            self.assertEqual(rec['incremental_cost_pv'], 0.0, name)
            pd.testing.assert_frame_equal(pol.fleet, base.fleet)

    def test_existing_subsidy_present_in_baseline(self):
        _, base, rec = paired_assessment(table(), FeebatePolicy())
        self.assertGreater(rec['existing_subsidy_baseline_pv'], 0)


class SciDefinition(unittest.TestCase):
    def test_baseline_car_scores_one_half_under_every_weighting(self):
        for w in [(0.4, 0.4, 0.2), (0.7, 0.2, 0.1), (0.2, 0.7, 0.1)]:
            self.assertAlmostEqual(table(weights=w).sci_base, 0.5, places=12)

    def test_sci_is_independent_of_transfers(self):
        tt = table()
        a = simulate(tt, FeebatePolicy()).technology['SCI_pre_transfer']
        b = simulate(tt, ACTIVE).technology['SCI_pre_transfer']
        pd.testing.assert_series_equal(a, b)

    def test_three_pillars_sum_to_sci_argument(self):
        tt = table()
        z = tt.pillars.sum(axis=1)
        np.testing.assert_allclose(tt.sci, 1 / (1 + np.exp(-5.0 * z)))


class Instruments(unittest.TestCase):
    def test_rebate_never_exceeds_cap(self):
        tt = table()
        big = FeebatePolicy(rebate_pivot=1e7, fuel_pivot=0.0, fee_rate=0.0)
        tech = simulate(tt, big).technology
        self.assertTrue((tech['rebate_share_of_price'] <= 0.30 + 1e-12).all())

    def test_fee_never_exceeds_cap(self):
        for cap in (0.10, 0.20, 0.30):
            tech = simulate(table(), FeebatePolicy(fee_rate=1e6, fee_cap_share=cap)).technology
            self.assertTrue((tech['fee_share_of_price'] <= cap + 1e-12).all())

    def test_fee_threshold_is_baseline_tce_same_cycle(self):
        for name in CYCLE_FILES:
            tt = table(name)
            tech = simulate(tt, FeebatePolicy(fee_rate=1.0, fee_threshold_mode="baseline_car")).technology
            self.assertEqual(tech.loc[0, 'fee_usd'], 0.0)        # baseline car pays nothing
            cleaner = tt.tce <= tt.tce[0]
            self.assertTrue((tech.loc[cleaner, 'fee_usd'] == 0).all())
            dirtier = ~cleaner
            np.testing.assert_allclose(tech.loc[dirtier, 'fee_usd'],
                                       np.minimum(0.3 * tt.price, tt.tce - tt.tce[0])[dirtier])

    def test_fee_threshold_fleet_average(self):
        for name in CYCLE_FILES:
            tt = table(name)
            tech = simulate(tt, FeebatePolicy(fee_rate=1.0)).technology
            self.assertTrue(min(tt.tce) < tt.tce_fleet_avg < max(tt.tce))
            dirtier = tt.tce > tt.tce_fleet_avg
            self.assertTrue((tech.loc[~dirtier, 'fee_usd'] == 0).all())
            self.assertTrue((tech.loc[dirtier, 'fee_usd'] > 0).all())

    def test_no_rebate_below_baseline_sci(self):
        tech = simulate(table(), ACTIVE).technology
        below = tech['SCI_pre_transfer'] <= tech.loc[0, 'SCI_pre_transfer']
        self.assertTrue((tech.loc[below, 'rebate_usd'] == 0).all())

    def test_fee_recorded_once_and_equals_buyer_payments(self):
        ms = MarketSettings()
        pol = simulate(table(), ACTIVE, ms)
        fees = pol.technology.set_index('model')['fee_usd']
        paid = (pol.fleet.assign(f=pol.fleet['model'].map(fees))
                .eval('f * vehicles').groupby(pol.fleet['year']).sum())
        np.testing.assert_allclose(paid.values, pol.fiscal['fees_usd'].values)

    def test_fee_raises_buyer_tco(self):
        tech = simulate(table(), FeebatePolicy(fee_rate=1.0)).technology
        np.testing.assert_allclose(tech['tco_net_usd'] - tech['tco_pre_usd'], tech['fee_usd'])

    def test_annual_sales_are_preserved(self):
        pol = simulate(table(), ACTIVE)
        self.assertTrue((pol.fleet.groupby('year')['vehicles'].sum() == 100000).all())


class FastPath(unittest.TestCase):
    def test_fast_objectives_equal_full_model(self):
        from policy_model_v3 import fast_objectives
        for name in CYCLE_FILES:
            tt = table(name); ms = MarketSettings(); base = simulate(tt, None, ms)
            for pol in (FeebatePolicy(), ACTIVE, FeebatePolicy(50000, 1.0, 5.0)):
                _, _, rec = paired_assessment(tt, pol, ms, base)
                sci, inc = fast_objectives(tt, pol, ms, base)
                self.assertAlmostEqual(sci, rec['fleet_sci_policy'], places=12)
                self.assertAlmostEqual(inc, rec['incremental_cost_pv'], delta=1e-3)


class AccountingEquivalence(unittest.TestCase):
    def test_matches_independent_reconcile(self):
        """Vectorised accounting equals the record-based reconcile() of Issue 1."""
        ms = MarketSettings(end_year=2029)
        tt = table()
        pol, base, rec = paired_assessment(tt, ACTIVE, ms)
        support = pol.technology.set_index('model')['additional_support_fraction']

        def flows(run, with_support):
            out = []
            for c in run.fleet.itertuples(index=False):
                i = tt.models.index(c.model)
                for y in range(c.year, ms.end_year + 1):
                    q = c.vehicles * tt.annual_energy[i, y - c.year]
                    out.append(EnergyFlow(y, c.fuel_type, q, tt.supply_price[i],
                                          tt.existing_rate[i],
                                          support[c.model] if with_support else 0.0))
            return out

        rebates = pol.fiscal.set_index('year')['rebates_usd'].to_dict()
        fees = pol.fiscal.set_index('year')['fees_usd'].to_dict()
        rows = reconcile(flows(base, False), flows(pol, True), base_year=ms.start_year,
                         end_year=ms.end_year, discount_rate=ms.discount_rate,
                         rebates_by_year=rebates, collected_fees_by_year=fees)
        total = sum(r['incremental_cost_pv_usd'] for r in rows)
        self.assertAlmostEqual(total, rec['incremental_cost_pv'], delta=1e-6 * abs(total) + 1e-6)


if __name__ == '__main__':
    unittest.main()
