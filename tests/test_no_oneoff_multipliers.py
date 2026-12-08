"""Reviewer 3: the one-off insurance (x1.03) and CO2 (x1.02) factors are removed."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'model'))
from car_model_optimized import Car


def make_car():
    return Car(name="t", model="t", price=0.0, initial_fuel_consumption=0.0, fuel_price=0.0,
               repair_percentage=0.0, co2_cost=0.05, co2_emissions=0.2, nox_cost=0.0,
               nox_emissions=0.0, co_cost=0.0, co_emissions=0.0, pm25_cost=0.0,
               pm25_emissions=0.0, sox_cost=0.0, sox_emissions=0.0, battery_capacity=0.0,
               annual_vkt=1000.0, maintenance_cost_per_km=0.0, initial_subsidy=0.0,
               fuel_subsidy=0.0, fuel_increase_rate=[0.0], insurance_cost=300.0,
               fuel_type="Gasoline")


class NoOneOffMultipliers(unittest.TestCase):
    def test_insurance_not_scaled(self):
        c = make_car()
        self.assertAlmostEqual(c.discounted_cash_flow_cost(0, 0.5, 0.0), 300.0, places=9)
        self.assertEqual(c.calculate_tco(3, 0.03, 0.0), c.calculate_tco(3, 0.0, 0.0))

    def test_co2_not_scaled(self):
        c = make_car()
        _, f = c.calculate_tce(1, 0.0, 0.5, 0, 0, 0, 0)
        self.assertAlmostEqual(f[0], 0.05 * 0.2 * 1000.0, places=9)


if __name__ == "__main__":
    unittest.main()
