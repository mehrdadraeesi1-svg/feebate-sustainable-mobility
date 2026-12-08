import unittest

import pandas as pd

from car_model_optimized import Car
from fiscal_accounting import compute_net_cost_to_government
from fleet_analysis import compute_discounted_gov_income
from fleet_simulation import simulate_fleet_evolution_with_dual_feebate
from config import _avg_sci
from optimizer import CycleResult


def make_car(name, subsidy):
    return Car(
        name=name, model=name, price=0.0,
        initial_fuel_consumption=10.0, fuel_price=2.0,
        repair_percentage=0.0, co2_cost=0.0, co2_emissions=0.0,
        nox_cost=0.0, nox_emissions=0.0, co_cost=0.0,
        co_emissions=0.0, pm25_cost=0.0, pm25_emissions=0.0,
        sox_cost=0.0, sox_emissions=0.0, battery_capacity=0.0,
        annual_vkt=100.0, maintenance_cost_per_km=0.0,
        initial_subsidy=0.0, fuel_subsidy=subsidy,
        fuel_increase_rate=[0.0, 0.0, 0.0], insurance_cost=0.0,
        fuel_type="Gasoline",
    )


class FiscalAccountingTests(unittest.TestCase):
    def test_tce_converts_mg_per_km_inventory_to_grams(self):
        car = make_car("unit-check", 0.0)
        car.nox_emissions = 1.0  # mg/km
        tce, flows = car.calculate_tce(1, 0.0, 0.0, 0, 0, 0, 0)
        expected = 0.006308662410889652 * (1.0 / 1000.0) * car.annual_vkt
        self.assertAlmostEqual(flows[0], expected, places=12)
        self.assertAlmostEqual(tce[-1], expected, places=12)

    def test_tce_uses_source_specific_factor_in_same_equation(self):
        car = make_car("upstream-check", 0.0)
        car.fuel_type = "Electricity"
        car.nox_emissions = 1.0  # mg/km
        _, flows = car.calculate_tce(1, 0.0, 0.0, 0, 0, 0, 0)
        expected = 0.004717496585298087 * (1.0 / 1000.0) * car.annual_vkt
        self.assertAlmostEqual(flows[0], expected, places=12)

    def test_government_income_is_discounted_once_and_has_no_side_effect(self):
        base = make_car("base", 0.0)
        alternative = make_car("alternative", 0.50)
        result = compute_discounted_gov_income(
            [base, alternative], 0.0, 0.10, 3, Car.battery_price_data
        )
        annual_fuel_cost = 2.0 * 10.0 * 100.0 / 100.0
        expected = (0.95 - 0.50) * annual_fuel_cost * sum(
            1.0 / (1.10 ** j) for j in range(3)
        )
        self.assertAlmostEqual(result["alternative"], expected, places=10)
        self.assertEqual(base.fuel_subsidy, 0.0)

    def test_reconciliation_uses_fleet_level_dollar_flows(self):
        sub = pd.DataFrame({
            "year": [2025], "initial_subsidy_usd": [1000.0],
            "fuel_subsidy_outlay_usd": [300.0],
        })
        income = pd.DataFrame({"year": [2025], "Igov_usd": [700.0]})
        penalty = pd.DataFrame({"year": [2025], "penalty_usd": [100.0]})
        result = compute_net_cost_to_government(sub, income, penalty).iloc[0]
        self.assertEqual(result["counterfactual_baseline_fuel_subsidy_usd"], 1000.0)
        self.assertEqual(result["net_cost_usd"], 200.0)

    def test_simulation_preserves_exact_annual_sales_volume(self):
        df = pd.read_csv("vehicle_WLTC - sci.csv")
        _, fleet, subsidy, income, penalty = (
            simulate_fleet_evolution_with_dual_feebate(
                df, start_year=2025, end_year=2027,
                annual_new_vehicles=1000,
            )
        )
        self.assertTrue((fleet.groupby("year")["vehicles"].sum() == 1000).all())
        self.assertFalse(subsidy["vehicles"].isna().any())
        self.assertFalse(income["vehicles"].isna().any())
        self.assertFalse(penalty["vehicles"].isna().any())

    def test_fleet_sci_is_vehicle_weighted(self):
        fleet = pd.DataFrame({
            "year": [2039, 2039],
            "SCI": [0.2, 0.8],
            "vehicles": [90, 10],
        })
        self.assertAlmostEqual(
            _avg_sci({"fleet_df": fleet, "target_year": 2039}), 0.26
        )

    def test_cycle_result_carries_seed_for_multiseed_aggregation(self):
        result = CycleResult(
            cycle="WLTC", seed=5,
            F=pd.DataFrame([[-0.8, 1.0]]).to_numpy(),
            X=pd.DataFrame([[1.0, 0.0, 1.0]]).to_numpy(),
            hv_trajectory=pd.Series([0.1]).to_numpy(), runtime_s=1.0,
            n_pareto=1, obj_names=["SCI", "cost"],
            obj_senses=["max", "min"], history_F=[],
        )
        self.assertEqual(result.seed, 5)


if __name__ == "__main__":
    unittest.main()
