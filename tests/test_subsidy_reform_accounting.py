import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from subsidy_reform_accounting import EnergyFlow, reconcile

class AccountingTests(unittest.TestCase):
    def account(self, baseline, policy, **kw):
        return reconcile(baseline, policy, base_year=2025, end_year=2026,
                         discount_rate=0.1, **kw)

    def test_identical_no_intervention_is_zero(self):
        flows = [EnergyFlow(2025, 'gasoline', 100, 1, .95)]
        self.assertEqual(self.account(flows, flows)[0]['incremental_cost_usd'], 0)

    def test_reform_saving_equals_consumer_bill_increase(self):
        b = [EnergyFlow(2025, 'gasoline', 100, 1, .95)]
        p = [EnergyFlow(2025, 'gasoline', 100, 1, .8)]
        row = self.account(b, p)[0]
        self.assertAlmostEqual(row['incremental_cost_usd'], -15)
        self.assertAlmostEqual(row['policy_consumer_energy_payment_usd'] -
                               row['baseline_consumer_energy_payment_usd'], 15)

    def test_fleet_energy_change_creates_actual_saving(self):
        b = [EnergyFlow(2025, 'gasoline', 100, 1, .95)]
        p = [EnergyFlow(2025, 'gasoline', 50, 1, .95),
             EnergyFlow(2025, 'electricity', 20, 1, .5)]
        self.assertAlmostEqual(self.account(b, p)[0]['incremental_cost_usd'], -37.5)

    def test_support_applies_to_remaining_bill(self):
        a = EnergyFlow(2025, 'gasoline', 100, 1, .8, .5).amounts()
        self.assertEqual(a['additional_support_usd'], 10)
        self.assertEqual(a['consumer_payment_usd'], 10)
        self.assertEqual(sum(a[k] for k in ('existing_subsidy_usd',
                         'additional_support_usd', 'consumer_payment_usd')), 100)

    def test_actual_fee_counted_once_and_discounted_once(self):
        row = self.account([], [], rebates_by_year={2026: 100},
                           collected_fees_by_year={2026: 20})[1]
        self.assertEqual(row['incremental_cost_usd'], 80)
        self.assertAlmostEqual(row['incremental_cost_pv_usd'], 80 / 1.1)

    def test_invalid_support_rejected(self):
        with self.assertRaises(ValueError):
            EnergyFlow(2025, 'gasoline', 100, 1, .95, 1.1)

if __name__ == '__main__':
    unittest.main()
