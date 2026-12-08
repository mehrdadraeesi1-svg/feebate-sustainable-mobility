"""Dimensionally consistent fiscal accounting for the feebate model."""

import pandas as pd


def compute_net_cost_to_government(subsidy_df, gov_income_df, penalty_df):
    """Reconcile discounted fleet-level fiscal flows by policy year.

    Net cost is incremental to the 95%-subsidised gasoline baseline::

        upfront rebates - avoided baseline fuel subsidy - penalties

    ``Igov_usd`` is the avoided fuel-subsidy outlay (baseline minus actual),
    not a second independent tax receipt. The actual fuel-subsidy outlay is
    retained as a reported gross flow but is not added again to net cost.
    """
    frames = {
        "subsidy": (subsidy_df, {
            "year", "initial_subsidy_usd", "fuel_subsidy_outlay_usd"
        }),
        "government income": (gov_income_df, {"year", "Igov_usd"}),
        "penalty": (penalty_df, {"year", "penalty_usd"}),
    }
    for label, (frame, columns) in frames.items():
        missing = columns.difference(frame.columns)
        if missing:
            raise ValueError(f"Missing {label} columns: {sorted(missing)}")

    subsidy_total = subsidy_df.groupby("year", as_index=False).agg(
        total_initial_rebates_usd=("initial_subsidy_usd", "sum"),
        total_fuel_subsidy_outlay_usd=("fuel_subsidy_outlay_usd", "sum"),
    )
    income_total = gov_income_df.groupby("year", as_index=False).agg(
        total_avoided_fuel_subsidy_usd=("Igov_usd", "sum")
    )
    penalty_total = penalty_df.groupby("year", as_index=False).agg(
        total_penalty_usd=("penalty_usd", "sum")
    )

    merged = subsidy_total.merge(income_total, on="year", how="outer")
    merged = merged.merge(penalty_total, on="year", how="outer").fillna(0.0)
    merged["counterfactual_baseline_fuel_subsidy_usd"] = (
        merged["total_fuel_subsidy_outlay_usd"]
        + merged["total_avoided_fuel_subsidy_usd"]
    )
    merged["net_cost_usd"] = (
        merged["total_initial_rebates_usd"]
        - merged["total_avoided_fuel_subsidy_usd"]
        - merged["total_penalty_usd"]
    )
    return merged.sort_values("year").reset_index(drop=True)
