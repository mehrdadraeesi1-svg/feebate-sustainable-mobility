"""
sensitivity.py — One-way sensitivity analysis for the framework
===============================================================
Sweeps one model parameter at a time at a fixed feebate pivot and reports how
the principal outputs respond:
  * average fleet SCI in the target year,
  * cumulative discounted net cost to government (USD),
  * a market-mix realism diagnostic (max year-to-year share swing, in pp).

Parameters covered (extend PARAM_SWEEPS to add more):
  discount_rate, beta_sci, lambda_logit, social cost of CO2 (via co2_cost column),
  grid renewable share (scales EV upstream emissions), fuel-subsidy reform
  (scales fossil fuel prices), and fleet_inertia (the stabilization parameter).

Each sweep is a single fleet simulation (fast). Run from the simulation folder:
    python -m sensitivity         # if placed in the framework package
or  python sensitivity.py
Outputs -> <out>/sensitivity/
"""

import os
import numpy as np
import pandas as pd

from fleet_simulation import simulate_fleet_evolution_with_dual_feebate
from fiscal_accounting import compute_net_cost_to_government


# Fixed mid-range "balanced" policy pivot for all one-way sweeps
DEFAULT_POLICY = dict(initial_subsidy_pivot=30000, fuel_subsidy_pivot=0.5,
                      penalty_rate=1.5, feebate_mode="market")
TARGET_YEAR = 2039
BASE_RENEWABLE = 0.081          # Iran 2022 grid: 91.9% fossil
GRID_FOSSIL_NOW = 1.0 - BASE_RENEWABLE
FOSSIL_FUELS = ["Gasoline", "CNG", "LPG", "Gasoline HEV", "CNG HEV ", "CNG HEV"]


def _share_swing(fleet_df):
    """Max minus min of the dominant-technology share across years (pp)."""
    yrs = sorted(fleet_df["year"].unique())
    tops = []
    for y in yrs:
        f = fleet_df[fleet_df["year"] == y]
        s = f["vehicles"] / f["vehicles"].sum() * 100
        tops.append(s.max())
    return max(tops) - min(tops)


def _run(df, policy=None, **overrides):
    p = dict(DEFAULT_POLICY)
    if policy:
        p.update(policy)
    p.update(overrides)
    _, fleet, sub, gi, pen = simulate_fleet_evolution_with_dual_feebate(df, **p)
    f39 = fleet[fleet["year"] == TARGET_YEAR]
    sci = (f39["SCI"] * f39["vehicles"]).sum() / f39["vehicles"].sum()
    net = compute_net_cost_to_government(sub, gi, pen)["net_cost_usd"].sum()
    sh = f39.set_index("model")["vehicles"]
    sh = (sh / sh.sum() * 100).round(1)
    return sci, net, sh, _share_swing(fleet)


def sweep_all(df, out_dir, policy=None):
    """Run every one-way sweep; return a tidy DataFrame and save it."""
    os.makedirs(out_dir, exist_ok=True)
    rows = []

    def add(analysis, param, value, sci, net, swing, note=""):
        rows.append(dict(analysis=analysis, parameter=param, value=value,
                         SCI_2039=None if sci is None else round(sci, 3),
                         net_cost_usd=round(net), share_swing_pp=round(swing),
                         note=note))

    # 1) Discount rate
    for r in [0.04, 0.06, 0.08, 0.10]:
        sci, net, sh, sw = _run(df, policy, discount_rate=r)
        add("discount_rate", "r", r, sci, net, sw, f"CNG={sh.get('ICE_CNG', 0)}%")

    # 2) Beta (SCI sigmoid steepness)
    for b in [3, 5, 8, 10]:
        sci, net, sh, sw = _run(df, policy, beta_sci=float(b))
        add("beta_sci", "beta", b, sci, net, sw)

    # 3) Lambda (logit concentration)
    for l in [10, 15, 20, 25]:
        sci, net, sh, sw = _run(df, policy, lambda_logit=float(l))
        add("lambda_logit", "lambda", l, sci, net, sw,
            f"top={sh.idxmax()}({sh.max()}%)")

    # 4) Social cost of CO2 ($/kg = $/ton / 1000)
    for scc_kg, label in [(0.01, 10), (0.02, 20), (0.035, 35), (0.05, 50)]:
        d = df.copy(); d["co2_cost"] = scc_kg
        sci, net, sh, sw = _run(d, policy)
        add("social_cost_co2", "usd_per_ton", label, sci, net, sw,
            f"EV={sh.get('EV', 0)}%")

    # 5) Grid greening (scale EV upstream emissions by fossil/fossil_now)
    for ren in [0.081, 0.20, 0.30, 0.50]:
        scale = (1.0 - ren) / GRID_FOSSIL_NOW
        d = df.copy()
        m = d["fuel_type"] == "Electricity"
        for col in ["co2_emissions", "sox_emissions", "pm25_emissions",
                    "nox_emissions", "co_emissions"]:
            if col in d.columns:
                d.loc[m, col] = d.loc[m, col] * scale
        sci, net, sh, sw = _run(d, policy)
        add("grid_greening", "renewable_share", ren, sci, net, sw,
            f"EV={sh.get('EV', 0)}%")

    # 6) Fuel-subsidy reform (scale fossil fuel prices)
    # Plausible reform range used in the manuscript: up to a doubling of
    # subsidized fossil-fuel prices.
    for mult in [1.0, 1.25, 1.5, 2.0]:
        d = df.copy()
        d.loc[d["fuel_type"].isin(FOSSIL_FUELS), "fuel_price"] *= mult
        sci, net, sh, sw = _run(d, policy)
        add("fuel_subsidy_reform", "price_multiplier", mult, sci, net, sw,
            f"CNG={sh.get('ICE_CNG', 0)}% EV={sh.get('EV', 0)}%")

    # 7) Fleet inertia (stabilization parameter) — NEW
    for inertia in [0.0, 0.80, 0.90, 0.95]:
        sci, net, sh, sw = _run(df, policy, fleet_inertia=inertia)
        add("fleet_inertia", "inertia", inertia, sci, net, sw,
            f"swing={sw:.0f}pp (lower=more physical)")

    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(out_dir, "sensitivity_results.csv"), index=False)
    return out


def main():
    import argparse
    from config import FrameworkConfig
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", default="TDC-2")
    ap.add_argument("--out", default="framework_results/sensitivity")
    args = ap.parse_args()

    cfg = FrameworkConfig()
    fname = cfg.cycles.get(args.cycle)
    if not fname or not os.path.exists(fname):
        raise SystemExit(f"data file for {args.cycle} not found ({fname})")
    df = pd.read_csv(fname)
    res = sweep_all(df, args.out)
    pd.set_option("display.width", 160)
    print(res.to_string(index=False))
    print(f"\nSaved -> {os.path.join(args.out, 'sensitivity_results.csv')}")


if __name__ == "__main__":
    main()
