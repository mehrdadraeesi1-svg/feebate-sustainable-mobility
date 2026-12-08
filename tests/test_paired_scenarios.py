import sys
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from run_paired_fiscal_scenarios import evaluate

class PairedTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.read_csv(Path(__file__).resolve().parents[1] / 'model' / 'vehicle_TDC-2 -sci.csv')

    def test_incomplete_rates_fail(self):
        with self.assertRaises(ValueError):
            evaluate(self.data, {'ICE': .95})

    def test_synthetic_no_support_no_policy_is_zero(self):
        rates = {m: 0.0 for m in self.data['model']}
        flows, baseline, policy = evaluate(self.data, rates, end_year=2027,
            policy=dict(initial_subsidy_pivot=0, fuel_subsidy_pivot=0, penalty_rate=0))
        self.assertTrue((flows['incremental_cost_pv_usd'] == 0).all())
        pd.testing.assert_frame_equal(baseline, policy)

    def test_synthetic_reform_and_discounting(self):
        rates = {m: .2 for m in self.data['model']}
        flows, baseline, policy = evaluate(self.data, rates, end_year=2027,
            policy=dict(initial_subsidy_pivot=30000, fuel_subsidy_pivot=.5,
                        penalty_rate=1.5, tce_threshold=0))
        self.assertTrue((baseline.groupby('year')['vehicles'].sum() == 100000).all())
        self.assertTrue((policy.groupby('year')['vehicles'].sum() == 100000).all())
        self.assertEqual(flows.iloc[0]['collected_fees_usd'], 0)
        self.assertTrue((flows.iloc[1:]['collected_fees_usd'] > 0).all())
        self.assertTrue((flows['baseline_existing_subsidy_usd'] > 0).all())
        self.assertTrue((flows['policy_existing_subsidy_usd'] == 0).all())
        expected = (flows['rebates_usd'] + flows['policy_additional_support_usd']
                    - flows['baseline_existing_subsidy_usd'] - flows['collected_fees_usd'])
        self.assertTrue(((flows['incremental_cost_usd'] - expected).abs() < 1e-6).all())
        self.assertTrue(((flows['incremental_cost_pv_usd'] - expected * flows['discount_factor']).abs() < 1e-6).all())

if __name__ == '__main__':
    unittest.main()
