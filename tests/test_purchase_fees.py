import sys
import inspect
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'model'))
from car_model_optimized import Car
from fleet_simulation import (compute_dual_feebate_with_emission_penalty,
                              simulate_fleet_evolution_with_dual_feebate)

class FeeTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.read_csv(Path(__file__).resolve().parents[1] / 'model' / 'vehicle_TDC-2 -sci.csv')

    def test_fee_does_not_reduce_gross_rebate(self):
        rebate, fuel, fee = compute_dual_feebate_with_emission_penalty(.8,.5,1000,.5,700,500,2)
        self.assertAlmostEqual(rebate,300)
        self.assertAlmostEqual(fee,400)
        self.assertAlmostEqual(fuel,.15)

    def test_fee_without_rebate_is_payable(self):
        rebate, _, fee = compute_dual_feebate_with_emission_penalty(.4,.5,1000,.5,700,500,2)
        self.assertEqual(rebate,0)
        self.assertEqual(fee,400)

    def test_tco_and_government_receive_same_once_only_fee(self):
        fields = inspect.signature(Car).parameters
        kwargs = {k:v for k,v in self.data.iloc[0].to_dict().items() if k in fields}
        a, b = Car(**kwargs), Car(**kwargs, purchase_fee=400)
        self.assertAlmostEqual(b.calculate_tco(3, .03, .06)[-1] - a.calculate_tco(3,.03,.06)[-1],400)
        self.assertAlmostEqual(b.calculate_igov(3,.06) - a.calculate_igov(3,.06),400)

    def test_applied_fees_follow_same_lag_as_rebates(self):
        sim = simulate_fleet_evolution_with_dual_feebate(self.data,end_year=2027,
            initial_subsidy_pivot=0,fuel_subsidy_pivot=0,penalty_rate=2,tce_threshold=0)
        fees = sim[4]
        self.assertTrue((fees.loc[fees.year == 2025,'penalty_per_vehicle_usd'] == 0).all())
        self.assertTrue((fees.loc[fees.year == 2026,'penalty_per_vehicle_usd'] > 0).any())
        expected = fees.penalty_per_vehicle_usd * fees.vehicles / fees.cohort_discount_factor
        self.assertTrue(((fees.penalty_usd - expected).abs() < 1e-8).all())
        zero = simulate_fleet_evolution_with_dual_feebate(self.data,end_year=2027,
            initial_subsidy_pivot=0,fuel_subsidy_pivot=0,penalty_rate=0)
        self.assertFalse(sim[1].loc[sim[1].year == 2026,'SCI'].equals(
            zero[1].loc[zero[1].year == 2026,'SCI']))

if __name__ == '__main__':
    unittest.main()
