import pandas as pd
import numpy as np
from car_model_optimized import Car
from fleet_analysis import (
    compute_vehicle_SCI_new,
    compute_discounted_gov_income,
    compute_fuel_subsidy_outlay,
)

def compute_dual_feebate_with_emission_penalty(sci, sci_base, initial_pivot, fuel_pivot, car_tce, tce_threshold, penalty_rate):
    """
    محاسبه یارانه دوگانه (اولیه و سوخت) با در نظر گرفتن جریمه آلایندگی.
    """
    base_rebate_potential = (sci - sci_base)
    
    initial_subsidy = max(0.0, base_rebate_potential * initial_pivot)
    fuel_subsidy_rebate = max(0.0, base_rebate_potential * fuel_pivot)

    penalty = max(0.0, car_tce - tce_threshold) * penalty_rate
    
    final_initial_subsidy = initial_subsidy  # Fee is charged separately, not deducted here.

    return final_initial_subsidy, fuel_subsidy_rebate, penalty


def simulate_fleet_evolution_with_dual_feebate(
    df_vehicles,
    start_year=2025,
    end_year=2039,
    annual_vkt=15000,
    annual_increase_rate=0.0,   # R3: ignored
    emission_increase_rate=0.0,  # R3: ignored
    discount_rate=0.06,
    initial_subsidy_pivot=300,
    fuel_subsidy_pivot=0.3,
    sci_weights=(0.4, 0.4, 0.2),
    beta_sci=5.0,
    lambda_logit=15,
    annual_new_vehicles=100000,
    feebate_mode="base",
    tce_threshold=500,
    penalty_rate=1.5,
    fleet_inertia=0.90,
    fixed_fuel_subsidies=None
):
    # fleet_inertia in [0,1): fraction of the previous year's fleet stock retained
    # each year. The annual purchase mix from the logit model is blended with the
    # existing stock so the fleet evolves gradually (physical stock turnover)
    # rather than being recomputed from scratch each year. inertia=0.0 reproduces
    # the original (memory-less) behaviour. This removes non-physical year-to-year
    # share oscillation without changing the per-technology subsidy/penalty
    # formulas. Aggregate fiscal totals can still change as technology volumes change.
    years = end_year - start_year + 1
    if fixed_fuel_subsidies is not None:
        missing = set(df_vehicles['model']) - set(fixed_fuel_subsidies)
        if missing:
            raise ValueError(f"Missing baseline subsidy rates: {sorted(missing)}")
        if any(not np.isfinite(v) or not 0 <= v <= 1 for v in fixed_fuel_subsidies.values()):
            raise ValueError("Fixed subsidy rates must be finite fractions in [0,1]")
        if any(v != 0 for v in (initial_subsidy_pivot, fuel_subsidy_pivot, penalty_rate)):
            raise ValueError("Fixed-rate baseline requires all feebate instruments zero")
    # **اصلاح کلیدی: تعریف صحیح لیست‌ها برای جلوگیری از ValueError**
    sci_logs, fleet_evolution = [], []
    subsidy_logs, gov_income_logs, penalty_logs = [], [], []

    initial_subsidy_dict = {model: 0.0 for model in df_vehicles['model'].unique()}
    fuel_subsidy_dict = (dict(fixed_fuel_subsidies) if fixed_fuel_subsidies is not None
                         else {model: 0.0 for model in df_vehicles['model'].unique()})
    purchase_fee_dict = {model: 0.0 for model in df_vehicles['model'].unique()}
    prev_shares = None  # carried fleet stock fractions for inertia blending

    for year in range(start_year, end_year + 1):
        cars = []
        for _, row in df_vehicles.iterrows():
            car = Car(
                name=row['name'], model=row['model'], price=row['price'],
                initial_fuel_consumption=row['initial_fuel_consumption'],
                fuel_price=row['fuel_price'], repair_percentage=row['repair_percentage'],
                co2_cost=row['co2_cost'], co2_emissions=row['co2_emissions'],
                nox_cost=row['nox_cost'], nox_emissions=row['nox_emissions'],
                co_cost=row['co_cost'], co_emissions=row['co_emissions'],
                pm25_cost=row['pm25_cost'], pm25_emissions=row['pm25_emissions'],
                sox_cost=row['sox_cost'], sox_emissions=row['sox_emissions'],
                battery_capacity=row['battery_capacity'], annual_vkt=annual_vkt,
                maintenance_cost_per_km=row['maintenance_cost_per_km'],
                initial_subsidy=initial_subsidy_dict.get(row['model'], 0.0),
                fuel_subsidy=fuel_subsidy_dict.get(row['model'], row['fuel_subsidy']),
                fuel_increase_rate=row['fuel_increase_rate'],
                insurance_cost=row['insurance_cost'],
                displacment_battery_replace=row.get('displacment_battery_replace', 160000.0),
                fuel_type=row['fuel_type'],
                purchase_fee=purchase_fee_dict[row['model']]
            )
            cars.append(car)

        baseline_car = cars[0]
        baseline_TCO = baseline_car.calculate_tco(years, annual_increase_rate, discount_rate)[-1]
        baseline_TCE, _ = baseline_car.calculate_tce(years, discount_rate, emission_increase_rate, V_m3=4.3e15, population=1_000_000, exposure_hours=2000, PPP_factor=1.5)
        baseline_TCE_final = baseline_TCE[-1]

        # Full vehicle-life values are used in the per-vehicle SCI.
        gov_income_dict = compute_discounted_gov_income(cars, annual_increase_rate, discount_rate, years, Car.battery_price_data)

        # Fiscal reporting is bounded by the policy horizon. A cohort purchased
        # in 2039 contributes one operating year, not a new 15-year stream that
        # extends to 2053. This also accounts for retained earlier cohorts:
        # their remaining operating flows are embedded in their purchase-cohort
        # NPVs through the common 2039 endpoint.
        remaining_policy_years = end_year - year + 1
        fiscal_gov_income_dict = compute_discounted_gov_income(
            cars, annual_increase_rate, discount_rate,
            remaining_policy_years, Car.battery_price_data
        )
        fuel_outlay_dict = compute_fuel_subsidy_outlay(
            cars, annual_increase_rate, discount_rate,
            remaining_policy_years,
            Car.battery_price_data
        )
        baseline_Igov = gov_income_dict[baseline_car.name]

        if feebate_mode == "base":
            sci_base = compute_vehicle_SCI_new(baseline_car, baseline_TCO, baseline_TCE_final, baseline_Igov, baseline_Igov, *sci_weights, beta_sci, annual_increase_rate, emission_increase_rate, discount_rate, years, Car.battery_price_data)
        elif feebate_mode == "market":
            all_scis = [compute_vehicle_SCI_new(c, baseline_TCO, baseline_TCE_final, baseline_Igov, gov_income_dict.get(c.name, 0.0), *sci_weights, beta_sci, annual_increase_rate, emission_increase_rate, discount_rate, years, Car.battery_price_data) for c in cars]
            sci_base = np.mean(all_scis)
        else:
            raise ValueError("feebate_mode must be 'base' or 'market'")

        sci_year_data = []
        
        next_purchase_fee_dict = {}
        next_initial_subsidy_dict = {}
        next_fuel_subsidy_dict = {}

        for car in cars:
            I_gov = gov_income_dict.get(car.name, 0.0)
            sci = compute_vehicle_SCI_new(car, baseline_TCO, baseline_TCE_final, baseline_Igov, I_gov, *sci_weights, beta_sci, annual_increase_rate, emission_increase_rate, discount_rate, years, Car.battery_price_data)
            
            car_tce_final, _ = car.calculate_tce(years, discount_rate, emission_increase_rate, V_m3=4.3e15, population=1_000_000, exposure_hours=2000, PPP_factor=1.5)

            init_sub, fuel_sub, penalty_amt = compute_dual_feebate_with_emission_penalty(
                sci, sci_base, initial_subsidy_pivot, fuel_subsidy_pivot,
                car_tce_final[-1], tce_threshold, penalty_rate
            )

            next_purchase_fee_dict[car.model] = penalty_amt
            next_initial_subsidy_dict[car.model] = init_sub
            next_fuel_subsidy_dict[car.model] = (fixed_fuel_subsidies[car.model]
                if fixed_fuel_subsidies is not None else fuel_sub)

            # Fiscal accounting uses the policy actually applied to this
            # cohort.  init_sub/fuel_sub above are the update for year t+1.
            subsidy_logs.append({
                "year": year,
                "model": car.model,
                "fuel_type": car.fuel_type,
                "initial_subsidy_per_vehicle_usd": car.initial_subsidy,
                "fuel_subsidy_fraction": car.fuel_subsidy,
                "fuel_subsidy_outlay_npv_per_vehicle_usd": fuel_outlay_dict[car.name],
            })
            gov_income_logs.append({
                "year": year,
                "model": car.model,
                "fuel_type": car.fuel_type,
                "Igov_per_vehicle_usd": fiscal_gov_income_dict[car.name],
            })
            penalty_logs.append({
                "year": year,
                "model": car.model,
                "fuel_type": car.fuel_type,
                "penalty_per_vehicle_usd": car.purchase_fee,
            })
            sci_logs.append({"year": year, "model": car.model, "fuel_type": car.fuel_type, "SCI": sci})
            
            sci_year_data.append({"model": car.model, "fuel_type": car.fuel_type, "SCI": sci})

        purchase_fee_dict = next_purchase_fee_dict
        initial_subsidy_dict = next_initial_subsidy_dict
        fuel_subsidy_dict = next_fuel_subsidy_dict

        df_sci = pd.DataFrame(sci_year_data)
        df_sci["exp"] = np.exp(lambda_logit * df_sci["SCI"])
        df_sci["P_choice"] = df_sci["exp"] / df_sci["exp"].sum()
        # Fleet inertia: blend this year's purchase mix with the retained stock so
        # the fleet turns over gradually instead of being recomputed from scratch.
        new_share = df_sci["P_choice"].to_numpy(dtype=float).copy()
        if prev_shares is None:
            stock_share = new_share
        else:
            stock_share = fleet_inertia * prev_shares + (1.0 - fleet_inertia) * new_share
        stock_share = stock_share / stock_share.sum()
        prev_shares = stock_share
        df_sci["P_choice"] = stock_share
        # Largest-remainder allocation preserves the exact annual market size;
        # independent rounding could produce 99,999 or 100,001 vehicles.
        expected_vehicles = df_sci["P_choice"] * annual_new_vehicles
        allocated = np.floor(expected_vehicles).astype(int)
        remainder = int(annual_new_vehicles - allocated.sum())
        if remainder > 0:
            order = (expected_vehicles - allocated).sort_values(
                ascending=False
            ).index[:remainder]
            allocated.loc[order] += 1
        df_sci["vehicles"] = allocated
        df_sci["year"] = year
        fleet_evolution.append(df_sci[["year", "model", "fuel_type", "vehicles", "SCI"]])

    fleet_df = pd.concat(fleet_evolution, ignore_index=True)

    def attach_volume_and_discount(records):
        df = pd.DataFrame(records).merge(
            fleet_df[["year", "model", "vehicles"]],
            on=["year", "model"], how="left", validate="one_to_one"
        )
        if df["vehicles"].isna().any():
            raise ValueError("Fiscal record could not be matched to fleet volume")
        df["cohort_discount_factor"] = (
            (1.0 + discount_rate) ** (df["year"] - start_year)
        )
        return df

    subsidy_df = attach_volume_and_discount(subsidy_logs)
    gov_income_df = attach_volume_and_discount(gov_income_logs)
    penalty_df = attach_volume_and_discount(penalty_logs)

    subsidy_df["initial_subsidy_usd"] = (
        subsidy_df["initial_subsidy_per_vehicle_usd"]
        * subsidy_df["vehicles"] / subsidy_df["cohort_discount_factor"]
    )
    subsidy_df["fuel_subsidy_outlay_usd"] = (
        subsidy_df["fuel_subsidy_outlay_npv_per_vehicle_usd"]
        * subsidy_df["vehicles"] / subsidy_df["cohort_discount_factor"]
    )
    gov_income_df["Igov_usd"] = (
        gov_income_df["Igov_per_vehicle_usd"]
        * gov_income_df["vehicles"] / gov_income_df["cohort_discount_factor"]
    )
    penalty_df["penalty_usd"] = (
        penalty_df["penalty_per_vehicle_usd"]
        * penalty_df["vehicles"] / penalty_df["cohort_discount_factor"]
    )

    return (
        pd.DataFrame(sci_logs), fleet_df, subsidy_df,
        gov_income_df, penalty_df
    )
