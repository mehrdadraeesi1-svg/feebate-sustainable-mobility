"""Explicit energy-subsidy reform accounting, in constant USD.

Rates and prices must be supplied by the caller; no Iranian price is assumed.
Baseline and policy records may have different technology volumes and energy use.
All input flows are undiscounted annual calendar-year totals.
"""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True)
class EnergyFlow:
    year: int
    carrier: str
    quantity: float
    supply_cost_per_unit: float
    existing_subsidy_fraction: float
    additional_support_fraction: float = 0.0

    def __post_init__(self):
        values = (self.quantity, self.supply_cost_per_unit,
                  self.existing_subsidy_fraction, self.additional_support_fraction)
        if not all(isfinite(v) for v in values):
            raise ValueError("Energy inputs must be finite")
        if self.quantity < 0 or self.supply_cost_per_unit < 0:
            raise ValueError("Quantity and supply cost must be nonnegative")
        if not 0 <= self.existing_subsidy_fraction <= 1:
            raise ValueError("Existing subsidy fraction must be in [0, 1]")
        if not 0 <= self.additional_support_fraction <= 1:
            raise ValueError("Additional support is a fraction of the remaining pump bill")

    def amounts(self):
        supply = self.quantity * self.supply_cost_per_unit
        existing = supply * self.existing_subsidy_fraction
        pump_bill = supply - existing
        additional = pump_bill * self.additional_support_fraction
        return {"supply_cost_usd": supply,
                "existing_subsidy_usd": existing,
                "additional_support_usd": additional,
                "consumer_payment_usd": pump_bill - additional}


def reconcile(baseline, policy, *, base_year, end_year, discount_rate,
              rebates_by_year=None, collected_fees_by_year=None):
    """Return annual fiscal difference: policy outlays minus baseline outlays.

    Fees must be amounts actually charged to buyers. This function does not
    calculate fees or infer them from reductions in rebates. Quantities must
    include all active cohorts within the stated common population boundary.
    Energy units may differ by carrier but must match each carrier's unit price.
    """
    if not isfinite(discount_rate) or discount_rate < 0 or end_year < base_year:
        raise ValueError("Invalid horizon or real discount rate")
    totals = {y: {s: {"existing_subsidy_usd": 0.0,
                       "additional_support_usd": 0.0,
                       "consumer_payment_usd": 0.0} for s in ("baseline", "policy")}
              for y in range(base_year, end_year + 1)}
    for label, records in (("baseline", baseline), ("policy", policy)):
        for record in records:
            if record.year not in totals:
                raise ValueError("Flow outside accounting horizon")
            if label == "baseline" and record.additional_support_fraction != 0:
                raise ValueError("No-intervention baseline cannot contain new support")
            for key, value in record.amounts().items():
                if key in totals[record.year][label]:
                    totals[record.year][label][key] += value
    rebates_by_year = rebates_by_year or {}
    collected_fees_by_year = collected_fees_by_year or {}
    for flows in (rebates_by_year, collected_fees_by_year):
        for year, amount in flows.items():
            if year not in totals or not isfinite(amount) or amount < 0:
                raise ValueError("Invalid annual transfer")
    rows = []
    for year, sides in totals.items():
        b, p = sides["baseline"], sides["policy"]
        rebate = rebates_by_year.get(year, 0.0)
        fee = collected_fees_by_year.get(year, 0.0)
        delta = (rebate - fee + p["existing_subsidy_usd"]
                 + p["additional_support_usd"] - b["existing_subsidy_usd"])
        factor = (1 + discount_rate) ** -(year - base_year)
        rows.append({"year": year, "baseline_existing_subsidy_usd": b["existing_subsidy_usd"],
                     "policy_existing_subsidy_usd": p["existing_subsidy_usd"],
                     "policy_additional_support_usd": p["additional_support_usd"],
                     "rebates_usd": rebate, "collected_fees_usd": fee,
                     "baseline_consumer_energy_payment_usd": b["consumer_payment_usd"],
                     "policy_consumer_energy_payment_usd": p["consumer_payment_usd"],
                     "discount_factor": factor, "incremental_cost_usd": delta,
                     "incremental_cost_pv_usd": delta * factor})
    return rows
