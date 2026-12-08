"""Revision-3 policy model: three-pillar SCI before new feebate transfers, paired fiscal accounting.

Design (responds to Reviewer 3, Issues 1-3, round 3):

* Existing energy subsidies (fraction of the unsubsidised supply cost, per
  technology) are present in BOTH the no-feebate baseline and the policy run.
* The SCI keeps its three pillars (consumer cost, external cost, government
  fiscal burden) and is computed BEFORE feebate transfers.  The government
  pillar is the lifetime existing-energy-subsidy burden of the vehicle relative
  to the baseline car, written in the same (1 - ratio) form as the other two
  pillars, so the baseline car scores exactly 0.5.
* Feebate instruments are set from the pre-transfer SCI relative to the
  baseline car ("base" pivot):
      rebate  = min(cap * price, max(0, (SCI - SCI_base) * rebate_pivot))
      support = min(1, max(0, (SCI - SCI_base) * fuel_pivot))   # share of remaining pump bill
      fee     = min(fee_cap * price, max(0, TCE - TCE_ref) * fee_rate)    # paid by the buyer
  where TCE_ref is (main) the sales-weighted lifetime external cost of the
  no-feebate market in the same cycle, or (supplementary, rebate-only variant)
  the TCE of the baseline gasoline car; same mileage, horizon and discount rate.
  Because the SCI does not depend on transfers, instruments apply in the same
  year; there is no circular update.
* Buyer choice uses a choice score with the same three pillars, in which the
  consumer pillar uses the net TCO after rebate, fee and additional support.
* Annual sales shares follow a partial-adjustment rule starting from the
  no-feebate market: s_t = rho * s_{t-1} + (1 - rho) * P_t.  ``vehicles`` are
  annual new sales; every fiscal flow is attached to actual sales cohorts.
* Incremental government cost (PV, base year = start_year):
      [rebates - fees + existing subsidy + additional support]_policy
      - [existing subsidy]_baseline
  Energy flows of each cohort run from its purchase year to end_year.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence

import numpy as np
import pandas as pd

from car_model_optimized import Car


@dataclass(frozen=True)
class MarketSettings:
    start_year: int = 2025
    end_year: int = 2039
    annual_vkt: float = 15000.0
    annual_increase_rate: float = 0.0    # R3: ignored by car_model_optimized (one-off factor removed)
    emission_increase_rate: float = 0.0  # R3: ignored (one-off factor removed)
    discount_rate: float = 0.06
    vehicle_life_years: int = 15
    annual_new_vehicles: int = 100000
    beta_sci: float = 5.0
    lambda_logit: float = 15.0
    adjustment_rho: float = 0.90


@dataclass(frozen=True)
class FeebatePolicy:
    rebate_pivot: float = 0.0          # USD per unit of SCI above the baseline car
    fuel_pivot: float = 0.0            # support fraction per unit of SCI above baseline
    fee_rate: float = 0.0              # USD fee per USD of lifetime TCE above threshold
    rebate_cap_share: float = 0.30     # rebate <= 30% of the vehicle price
    fee_cap_share: float = 0.30        # fee <= 30% of the vehicle price (scenario assumption)
    fee_threshold_usd: Optional[float] = None   # explicit threshold (overrides the mode)
    fee_threshold_mode: str = "fleet_average"   # "fleet_average" (main) | "baseline_car" (supplementary)

    def __post_init__(self):
        if self.fee_threshold_mode not in ("fleet_average", "baseline_car"):
            raise ValueError("fee_threshold_mode must be 'fleet_average' or 'baseline_car'")
        for name in ("rebate_pivot", "fuel_pivot", "fee_rate",
                     "rebate_cap_share", "fee_cap_share", "fee_threshold_usd"):
            v = getattr(self, name)
            if v is None and name == "fee_threshold_usd":
                continue
            if isinstance(v, str):
                continue
            if not np.isfinite(v) or v < 0:
                raise ValueError(f"{name} must be finite and nonnegative")

    @property
    def is_null(self) -> bool:
        return self.rebate_pivot == 0 and self.fuel_pivot == 0 and self.fee_rate == 0


def _sigmoid(z):
    z = np.asarray(z, dtype=float)
    return np.where(z >= 0, 1 / (1 + np.exp(-z)), np.exp(z) / (1 + np.exp(z)))


def _make_car(row, annual_vkt, fuel_subsidy):
    return Car(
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
        initial_subsidy=0.0, fuel_subsidy=fuel_subsidy,
        fuel_increase_rate=row['fuel_increase_rate'],
        insurance_cost=row['insurance_cost'],
        displacment_battery_replace=row.get('displacment_battery_replace', 160000.0),
        fuel_type=row['fuel_type'], purchase_fee=0.0,
    )


@dataclass
class TechnologyTable:
    """Pre-transfer, policy-independent quantities per technology."""
    models: list
    fuel_types: list
    price: np.ndarray
    existing_rate: np.ndarray
    tco_pre: np.ndarray          # lifetime discounted TCO with existing subsidy only
    tce: np.ndarray              # lifetime discounted external cost
    pv_fuel_supply: np.ndarray   # PV of unsubsidised fuel supply cost per vehicle
    gov_burden: np.ndarray       # PV of existing energy subsidy per vehicle
    pillars: np.ndarray          # (n, 3) consumer, environment, government terms
    sci: np.ndarray              # pre-transfer SCI
    sci_base: float
    annual_energy: np.ndarray    # (n, life) energy units per vehicle by age
    supply_price: np.ndarray     # USD per energy unit
    weights: tuple = field(default=(0.4, 0.4, 0.2))
    tce_fleet_avg: float = float("nan")   # sales-weighted TCE of the no-feebate market


def build_technology_table(data: pd.DataFrame, existing_rates: Dict[str, float],
                           weights=(0.4, 0.4, 0.2),
                           ms: MarketSettings = MarketSettings(), *, damage_factors=None) -> TechnologyTable:
    missing = set(data['model']) - set(existing_rates)
    if missing:
        raise ValueError(f"Missing existing subsidy rates: {sorted(missing)}")
    if any(v is None or not 0 <= v <= 1 for v in existing_rates.values()):
        raise ValueError("Existing subsidy rates must be fractions in [0, 1]")
    if not np.isclose(sum(weights), 1.0):
        raise ValueError("SCI weights must sum to 1")

    L, r = ms.vehicle_life_years, ms.discount_rate
    rows = [row for _, row in data.iterrows()]
    rates = np.array([float(existing_rates[row['model']]) for row in rows])
    tco, tce, pv_fuel, energy = [], [], [], []
    for row, s_e in zip(rows, rates):
        car = _make_car(row, ms.annual_vkt, s_e)
        tco.append(car.calculate_tco(L, ms.annual_increase_rate, r)[-1])
        tce.append(car.calculate_tce(L, r, ms.emission_increase_rate,
                                     0, 0, 0, 0, damage_factors=(None if damage_factors is None
                                                                else damage_factors[row["name"]]))[0][-1])
        full = _make_car(row, ms.annual_vkt, 1.0)
        pv_fuel.append(sum(full.cash_flow(L, ms.annual_increase_rate, r, type_cal=1)))
        growth = np.array(json.loads(row['fuel_increase_rate'])
                          if isinstance(row['fuel_increase_rate'], str)
                          else row['fuel_increase_rate'], dtype=float)
        ages = np.minimum(np.arange(L), len(growth) - 1)
        energy.append(ms.annual_vkt / 100 * row['initial_fuel_consumption'] * (1 + growth[ages]))

    tco, tce, pv_fuel = map(np.asarray, (tco, tce, pv_fuel))
    gov = rates * pv_fuel
    a_t, a_e, a_g = weights
    cons = a_t * (1 - tco / tco[0])
    env = a_e * (1 - tce / tce[0])
    govt = a_g * (1 - gov / gov[0]) if gov[0] > 0 else np.zeros_like(gov)
    pillars = np.column_stack([cons, env, govt])
    sci = _sigmoid(ms.beta_sci * pillars.sum(axis=1))
    # No-feebate market shares (choice score without transfers = pre-transfer SCI).
    p0 = _logit(sci, ms.lambda_logit)
    tce_fleet = float((p0 * tce).sum())
    return TechnologyTable(
        models=[row['model'] for row in rows],
        fuel_types=[row['fuel_type'] for row in rows],
        price=np.array([float(row['price']) for row in rows]),
        existing_rate=rates, tco_pre=tco, tce=tce, pv_fuel_supply=pv_fuel,
        gov_burden=gov, pillars=pillars, sci=sci, sci_base=float(sci[0]),
        annual_energy=np.vstack(energy),
        supply_price=np.array([float(row['fuel_price']) for row in rows]),
        weights=tuple(weights), tce_fleet_avg=tce_fleet,
    )


def instruments(tt: TechnologyTable, policy: FeebatePolicy):
    gap = np.maximum(0.0, tt.sci - tt.sci_base)
    rebate = np.minimum(policy.rebate_cap_share * tt.price, gap * policy.rebate_pivot)
    support = np.minimum(1.0, gap * policy.fuel_pivot)
    if policy.fee_threshold_usd is not None:
        threshold = policy.fee_threshold_usd
    elif policy.fee_threshold_mode == "baseline_car":
        threshold = tt.tce[0]
    else:
        threshold = tt.tce_fleet_avg
    fee = np.minimum(policy.fee_cap_share * tt.price,
                     np.maximum(0.0, tt.tce - threshold) * policy.fee_rate)
    return rebate, support, fee


def choice_score(tt: TechnologyTable, rebate, support, fee, ms: MarketSettings):
    pv_support = support * (1 - tt.existing_rate) * tt.pv_fuel_supply
    tco_net = tt.tco_pre - rebate + fee - pv_support
    a_t = tt.weights[0]
    cons_net = a_t * (1 - tco_net / tt.tco_pre[0])
    z = cons_net + tt.pillars[:, 1] + tt.pillars[:, 2]
    return _sigmoid(ms.beta_sci * z), tco_net


def _logit(score, lam):
    u = lam * (score - score.max())
    e = np.exp(u)
    return e / e.sum()


def _allocate(shares, total):
    expected = shares * total
    alloc = np.floor(expected).astype(int)
    rem = int(total - alloc.sum())
    if rem > 0:
        alloc[np.argsort(-(expected - alloc))[:rem]] += 1
    return alloc


@dataclass
class RunResult:
    fleet: pd.DataFrame          # year, model, vehicles (annual sales), share, SCI, choice score
    technology: pd.DataFrame     # per-technology instruments and pillars
    fiscal: pd.DataFrame         # annual flows (undiscounted and PV)
    fleet_sci_target: float
    pv_rebates: float
    pv_fees: float
    pv_existing_subsidy: float
    pv_additional_support: float


def simulate(tt: TechnologyTable, policy: Optional[FeebatePolicy],
             ms: MarketSettings = MarketSettings()) -> RunResult:
    policy = policy or FeebatePolicy()
    n = len(tt.models)
    zero = np.zeros(n)
    rebate, support, fee = instruments(tt, policy)
    score0, _ = choice_score(tt, zero, zero, zero, ms)
    score, tco_net = choice_score(tt, rebate, support, fee, ms)
    p0, p = _logit(score0, ms.lambda_logit), _logit(score, ms.lambda_logit)

    years = np.arange(ms.start_year, ms.end_year + 1)
    shares, sales = [], []
    prev = p0
    for _ in years:
        s = ms.adjustment_rho * prev + (1 - ms.adjustment_rho) * p
        s = s / s.sum()
        shares.append(s)
        sales.append(_allocate(s, ms.annual_new_vehicles))
        prev = s
    shares, sales = np.array(shares), np.array(sales)       # (T, n)

    # Annual energy and fiscal flows: cohort c active from its year to end_year.
    T, L = len(years), tt.annual_energy.shape[1]
    energy = np.zeros((T, n))
    for c in range(T):
        for y in range(c, T):
            age = y - c
            if age < L:
                energy[y] += sales[c] * tt.annual_energy[:, age]
    supply_cost = energy * tt.supply_price
    existing = supply_cost * tt.existing_rate
    additional = (supply_cost - existing) * support
    rebates = sales * rebate
    fees = sales * fee
    disc = (1 + ms.discount_rate) ** -(years - ms.start_year)

    fiscal = pd.DataFrame({
        "year": years,
        "rebates_usd": rebates.sum(1), "fees_usd": fees.sum(1),
        "existing_subsidy_usd": existing.sum(1),
        "additional_support_usd": additional.sum(1),
        "energy_supply_cost_usd": supply_cost.sum(1),
        "discount_factor": disc,
    })
    fiscal["gross_outlay_usd"] = (fiscal["rebates_usd"] - fiscal["fees_usd"]
                                  + fiscal["existing_subsidy_usd"]
                                  + fiscal["additional_support_usd"])
    fiscal["gross_outlay_pv_usd"] = fiscal["gross_outlay_usd"] * disc

    fleet = pd.DataFrame({
        "year": np.repeat(years, n),
        "model": np.tile(tt.models, T),
        "fuel_type": np.tile(tt.fuel_types, T),
        "vehicles": sales.ravel(),
        "share": shares.ravel(),
        "SCI": np.tile(tt.sci, T),
        "choice_score": np.tile(score, T),
    })
    tech = pd.DataFrame({
        "model": tt.models, "price_usd": tt.price,
        "existing_subsidy_rate": tt.existing_rate,
        "tco_pre_usd": tt.tco_pre, "tco_net_usd": tco_net, "tce_usd": tt.tce,
        "gov_burden_usd": tt.gov_burden,
        "pillar_consumer": tt.pillars[:, 0], "pillar_environment": tt.pillars[:, 1],
        "pillar_government": tt.pillars[:, 2],
        "SCI_pre_transfer": tt.sci, "choice_score": score,
        "rebate_usd": rebate, "rebate_share_of_price": rebate / tt.price,
        "additional_support_fraction": support, "fee_usd": fee,
        "fee_share_of_price": fee / tt.price,
        "fee_threshold_usd": (policy.fee_threshold_usd if policy.fee_threshold_usd is not None
                              else (tt.tce[0] if policy.fee_threshold_mode == "baseline_car" else tt.tce_fleet_avg)),
        "share_target_year": shares[-1],
    })
    w = sales[-1]
    return RunResult(
        fleet=fleet, technology=tech, fiscal=fiscal,
        fleet_sci_target=float((tt.sci * w).sum() / w.sum()),
        pv_rebates=float((fiscal["rebates_usd"] * disc).sum()),
        pv_fees=float((fiscal["fees_usd"] * disc).sum()),
        pv_existing_subsidy=float((fiscal["existing_subsidy_usd"] * disc).sum()),
        pv_additional_support=float((fiscal["additional_support_usd"] * disc).sum()),
    )


def paired_assessment(tt: TechnologyTable, policy: FeebatePolicy,
                      ms: MarketSettings = MarketSettings(),
                      baseline: Optional[RunResult] = None):
    """Return (policy_run, baseline_run, reconciliation dict)."""
    base = baseline or simulate(tt, None, ms)
    pol = simulate(tt, policy, ms)
    rec = {
        "rebates_pv": pol.pv_rebates,
        "fees_pv": pol.pv_fees,
        "additional_support_pv": pol.pv_additional_support,
        "existing_subsidy_policy_pv": pol.pv_existing_subsidy,
        "existing_subsidy_baseline_pv": base.pv_existing_subsidy,
        "existing_subsidy_change_pv": pol.pv_existing_subsidy - base.pv_existing_subsidy,
    }
    rec["incremental_cost_pv"] = (rec["rebates_pv"] - rec["fees_pv"]
                                  + rec["additional_support_pv"]
                                  + rec["existing_subsidy_change_pv"])
    rec["fleet_sci_policy"] = pol.fleet_sci_target
    rec["fleet_sci_baseline"] = base.fleet_sci_target
    return pol, base, rec


def load_rates(path) -> Dict[str, float]:
    with open(path, encoding="utf-8-sig") as fh:
        return {k: float(v) for k, v in json.load(fh).items()}


def fast_objectives(tt: TechnologyTable, policy: FeebatePolicy,
                    ms: MarketSettings, baseline: RunResult):
    """Numpy-only version of paired_assessment for the optimiser.

    Returns (fleet_sci_target, incremental_cost_pv).  Identical arithmetic to
    simulate()/paired_assessment(); tests assert equality.
    """
    n = len(tt.models); zero = np.zeros(n)
    rebate, support, fee = instruments(tt, policy)
    score0, _ = choice_score(tt, zero, zero, zero, ms)
    score, _ = choice_score(tt, rebate, support, fee, ms)
    p0, p = _logit(score0, ms.lambda_logit), _logit(score, ms.lambda_logit)
    T = ms.end_year - ms.start_year + 1; L = tt.annual_energy.shape[1]
    sales = np.empty((T, n)); prev = p0
    for k in range(T):
        s = ms.adjustment_rho * prev + (1 - ms.adjustment_rho) * p; s = s / s.sum()
        sales[k] = _allocate(s, ms.annual_new_vehicles); prev = s
    energy = np.zeros((T, n))
    for c in range(T):
        ages = np.arange(0, min(T - c, L))
        energy[c:c + len(ages)] += sales[c] * tt.annual_energy[:, ages].T
    supply = energy * tt.supply_price
    existing = supply * tt.existing_rate
    additional = (supply - existing) * support
    disc = (1 + ms.discount_rate) ** -np.arange(T)
    pv = lambda a: float((a.sum(1) * disc).sum())
    inc = (pv(sales * rebate) - pv(sales * fee) + pv(existing) + pv(additional)
           - baseline.pv_existing_subsidy)
    w = sales[-1]
    return float((tt.sci * w).sum() / w.sum()), inc
