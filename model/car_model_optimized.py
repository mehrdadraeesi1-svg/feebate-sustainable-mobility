import numpy as np
import pandas as pd


# Benefit-transferred Defra 2025 central damage factors (2024 USD/g).
# CO is not monetized because the selected Defra damage-cost set provides no
# directly comparable CO factor.
DAMAGE_FACTORS_USD_PER_G = {
    'tailpipe': {'co': 0.0, 'nox': 0.006308662410889652,
                 'pm25': 0.056103636913862914, 'sox': 0.012122573144188442},
    'upstream': {'co': 0.0, 'nox': 0.004717496585298087,
                 'pm25': 0.052951388386200275, 'sox': 0.012122573144188442},
}
import json
from typing import Optional, Union


class Car:
    battery_price_data = pd.DataFrame({
        'year': [2013, 2014, 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2025, 2030, 2050],
        'price($/kwh)': [780, 692, 448, 345, 258, 211, 183, 160, 150, 161, 139, 113, 80, 71]
    })

    fuel_to_gge = {
        'Gasoline': 1.00, 'Low Sulfur Diesel': 1.12, 'Biodiesel B100': 1.05,
        'Biodiesel B20': 1.11, 'Renewable Diesel': 1.08, 'LPG': 0.74,
        'Compressed Natural Gas (CNG)': 0.267, 'Liquefied Natural Gas (LNG)': 0.19,
        'Ethanol/E100': 0.67, 'Methanol': 0.50, 'Hydrogen': 0.45, 'Electricity': 0.030
    }

    fuel_to_dge = {
        'Gasoline': 0.88, 'Low Sulfur Diesel': 0.88, 'Biodiesel B100': 0.93,
        'Biodiesel B20': 0.99, 'Renewable Diesel': 0.96, 'Propane (LPG)': 0.66,
        'Compressed Natural Gas (CNG)': 0.23, 'Liquefied Natural Gas (LNG)': 0.17,
        'Ethanol/E100': 0.59, 'Methanol': 0.45, 'Hydrogen': 0.40, 'Electricity': 0.027
    }

    def __init__(self, name: str, model: str, price: float, initial_fuel_consumption: float,
                 fuel_price: float, repair_percentage: float, co2_cost: float,
                 co2_emissions: float, nox_cost: float, nox_emissions: float, co_cost: float,
                 co_emissions: float, pm25_cost: float, pm25_emissions: float,
                 sox_cost: float, sox_emissions: float,
                 battery_capacity: float, annual_vkt: float, maintenance_cost_per_km: float,
                 initial_subsidy: float, fuel_subsidy: float, fuel_increase_rate: Union[str, list],
                 insurance_cost: float, displacment_battery_replace: float = 160000.0,
                 fuel_type: str = 'Gasoline', purchase_fee: float = 0.0):

        if not np.isfinite(purchase_fee) or purchase_fee < 0:
            raise ValueError("Purchase fee must be finite and nonnegative")
        self.purchase_fee = float(purchase_fee)
        self.name = name
        self.model = model
        self.price = price
        self.initial_fuel_consumption = initial_fuel_consumption
        self.fuel_price = fuel_price
        self.repair_percentage = repair_percentage
        self.co2_cost = co2_cost
        self.co2_emissions = co2_emissions
        self.nox_cost = nox_cost
        self.nox_emissions = nox_emissions
        self.sox_cost = sox_cost
        self.sox_emissions = sox_emissions
        self.co_cost = co_cost
        self.co_emissions = co_emissions
        self.pm25_cost = pm25_cost
        self.pm25_emissions = pm25_emissions
        self.battery_capacity = battery_capacity
        self.annual_vkt = annual_vkt
        self.maintenance_cost_per_km = maintenance_cost_per_km
        self.initial_subsidy = initial_subsidy
        self.fuel_subsidy = fuel_subsidy
        self.fuel_increase_rate = np.array(json.loads(fuel_increase_rate)) if isinstance(fuel_increase_rate, str) else np.array(fuel_increase_rate)
        self.insurance_cost = insurance_cost
        self.displacment_battery_replace = displacment_battery_replace
        self.fuel_type = fuel_type

    def calculate_FC_gge(self) -> float:
        if self.fuel_type == 'Gasoline':
            return self.initial_fuel_consumption * 0.264172
        elif self.fuel_type == 'Hydrogen':
            return (self.initial_fuel_consumption / 1000) * self.fuel_to_gge[self.fuel_type]
        elif self.fuel_type == 'Compressed Natural Gas (CNG)':
            return self.initial_fuel_consumption * self.fuel_to_gge[self.fuel_type]
        else:
            return self.initial_fuel_consumption * self.fuel_to_gge.get(self.fuel_type, 1.0)

    def calculate_FC_dge(self) -> float:
        if self.fuel_type == 'Hydrogen':
            return (self.initial_fuel_consumption / 1000) * self.fuel_to_dge[self.fuel_type]
        else:
            return self.initial_fuel_consumption * self.fuel_to_dge.get(self.fuel_type, 1.0)

    def predict_battery_cost(self, year: int, battery_price_df: Optional[pd.DataFrame] = None) -> float:
        df = battery_price_df if battery_price_df is not None else self.battery_price_data
        closest_year = df.iloc[(df['year'] - year).abs().argsort()[:1]]
        return closest_year['price($/kwh)'].values[0]


    def convert_gal_to_l(self, gal: float) -> float:
        return gal * 3.78541

    def discounted_cash_flow_cost(self, j: int, annual_increase_rate: float, discount_rate: float,
                                   battery_price_df: Optional[pd.DataFrame] = None,
                                   cumulative_distance: float = 0, type_cal: int = 0) -> float:
        year = 2024 + j
        battery_price_df = battery_price_df if battery_price_df is not None else self.battery_price_data

        fuel_consumption = self.initial_fuel_consumption * (1 + self.fuel_increase_rate[min(j, len(self.fuel_increase_rate)-1)])
        fuel_cost = self.fuel_price * fuel_consumption * self.annual_vkt / 100
        maintenance_cost = self.maintenance_cost_per_km * (1 + self.repair_percentage) * self.annual_vkt
        # R3 (Reviewer 3): the former one-off factor (1 + annual_increase_rate) was applied
        # identically in every year, i.e. it was not a growth rate. Removed; the argument is
        # kept only for backward-compatible signatures and is ignored.
        insurance_cost = self.insurance_cost

        battery_cost_annual = 0
        if cumulative_distance >= self.displacment_battery_replace and self.fuel_type == 'Electricity':
            battery_cost_annual = self.predict_battery_cost(year, battery_price_df) * self.battery_capacity

        if type_cal == 0:
            total_cost = fuel_cost * (1 - self.fuel_subsidy) + maintenance_cost + insurance_cost + battery_cost_annual
        elif type_cal == 1:
            total_cost = fuel_cost * self.fuel_subsidy
        elif type_cal == 2:
            total_cost = -fuel_cost * self.fuel_subsidy
        else:
            total_cost = 0

        return total_cost / ((1 + discount_rate) ** j)

    def cash_flow(self, years: int, annual_increase_rate: float, discount_rate: float,
                  battery_price_df: Optional[pd.DataFrame] = None, type_cal: int = 0) -> list:
        cash_flows = []
        cumulative_distance = 0
        for j in range(years):
            cumulative_distance += self.annual_vkt
            discounted_cost = self.discounted_cash_flow_cost(j, annual_increase_rate, discount_rate,
                                                             battery_price_df, cumulative_distance, type_cal)
            cash_flows.append(discounted_cost)
            if cumulative_distance >= self.displacment_battery_replace:
                cumulative_distance = 0
        return cash_flows

    def calculate_tco(self, years: int, annual_increase_rate: float, discount_rate: float,
                      battery_price_df: Optional[pd.DataFrame] = None, type_cal: int = 0) -> list:
        I_0 = self.price + self.purchase_fee - self.initial_subsidy
        cash_flows = self.cash_flow(years, annual_increase_rate, discount_rate, battery_price_df, type_cal)
        tco = [I_0]
        for i in range(years):
            tco.append(tco[i] + cash_flows[i])
        return tco

    def calculate_npv(self, discount_rate: float, years: int = 15,
                      battery_price_df: Optional[pd.DataFrame] = None, type_cal: int = 0) -> tuple:
        cash_flows = self.cash_flow(years, 0.0, discount_rate, battery_price_df, type_cal)
        I_0 = self.initial_subsidy
        npv = -I_0 + sum(cash_flows)
        roi = npv - I_0
        return npv, roi

    def calculate_tce(self, years: int, discount_rate: float, emission_increase_rate: float,
                      V_m3: float, population: float, exposure_hours: float, PPP_factor: float,
                      *, damage_factors=None) -> tuple:
        """Return discounted external-emission costs in 2024 USD.

        Inventory units: CO2 kg/km, CO g/km, and NOx/PM2.5/SOx mg/km.
        Local-air-pollution factors are the Defra 2025 central damage costs,
        transferred to Iran using PPP GDP per capita and income elasticity 0.8.
        ``V_m3``, ``population``, ``exposure_hours`` and ``PPP_factor`` are
        retained only for backward-compatible callers.
        """
        source = 'upstream' if self.fuel_type in ['Electricity', 'Hydrogen'] else 'tailpipe'
        factor = DAMAGE_FACTORS_USD_PER_G[source] if damage_factors is None else damage_factors
        tce_flows = []
        for j in range(years):
            # R3: former one-off factor (1 + emission_increase_rate) removed (argument ignored).
            co2_ = self.co2_emissions
            local_pollutant_cost = (
                factor['co'] * self.co_emissions
                + factor['nox'] * self.nox_emissions / 1000
                + factor['pm25'] * self.pm25_emissions / 1000
                + factor['sox'] * self.sox_emissions / 1000
            )
            total_emission_cost = (
                self.co2_cost * co2_ + local_pollutant_cost
            ) * self.annual_vkt
            discounted_cost = total_emission_cost / ((1 + discount_rate) ** j)
            tce_flows.append(discounted_cost)

        tce = [0.0]
        for i in range(years):
            tce.append(tce[i] + tce_flows[i])

        return tce, tce_flows
        
    def calculate_igov(self, years: int, discount_rate: float) -> float:
        """
        Calculates the Net Present Value of government income (taxes - subsidies).
        This implementation assumes income is the negative of fuel subsidies.
        """
        # Using cash_flow with type_cal=2 to get the NPV of negative subsidies
        # which represents government income in this model.
        income_flows = self.cash_flow(years, 0.0, discount_rate, type_cal=2)
        # The initial subsidy is a cost, so it's subtracted.
        npv_income = self.purchase_fee - self.initial_subsidy + sum(income_flows)
        return npv_income

    def as_dict(self) -> dict:
        return vars(self)

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame([self.as_dict()])
