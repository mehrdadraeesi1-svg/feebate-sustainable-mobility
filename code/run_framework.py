"""
run_framework.py — Entry point: optimize ALL cycles and analyze policy
======================================================================
Runs the full pipeline for every driving cycle declared in config.CYCLES,
extracts strategic points, computes the cross-cycle Fiscal Information Gap,
writes tidy CSV/JSON summaries, and saves all figures.

Usage
-----
    # Full run (paper settings: pop=200, n_gen=150)
    python run_framework.py

    # Quick smoke test (pop=40, n_gen=15)
    python run_framework.py --quick

    # Custom budget
    python run_framework.py --pop 120 --gen 80

    # Subset of cycles
    python run_framework.py --cycles WLTC TDC-2

Place this file (and the rest of feebate_framework/) in the same directory as
your fleet_simulation.py / car_model_optimized.py / plot_fleet_and_sci.py and
the vehicle_*.csv files, or run with that directory on PYTHONPATH.
"""

import os
import sys
import json
import argparse
import pandas as pd

from config import FrameworkConfig, quick_test_config
from optimizer import run_cycle
from policy_analysis import summarize_all, fiscal_information_gap, strategic_points
from plotting import plot_cycle, plot_combined_fronts, plot_fiscal_gap


def parse_args():
    ap = argparse.ArgumentParser(description="Feebate optimization framework")
    ap.add_argument("--quick", action="store_true", help="small budget smoke test")
    ap.add_argument("--pop", type=int, default=None, help="NSGA-II population size")
    ap.add_argument("--gen", type=int, default=None, help="number of generations")
    ap.add_argument("--cycles", nargs="*", default=None, help="subset of cycle names")
    ap.add_argument("--out", type=str, default=None, help="output base directory")
    ap.add_argument("--target-year", type=int, default=None)
    return ap.parse_args()


def build_config(args) -> FrameworkConfig:
    cfg = quick_test_config() if args.quick else FrameworkConfig()
    if args.pop is not None:
        cfg.opt.pop_size = args.pop
    if args.gen is not None:
        cfg.opt.n_gen = args.gen
    if args.target_year is not None:
        cfg.opt.target_year = args.target_year
    if args.out is not None:
        cfg.out.base_dir = args.out
    if args.cycles:
        cfg.cycles = {k: v for k, v in cfg.cycles.items() if k in args.cycles}
    return cfg


def main():
    args = parse_args()
    cfg = build_config(args)
    os.makedirs(cfg.out.base_dir, exist_ok=True)

    print("=" * 78)
    print(f"FEEBATE FRAMEWORK | pop={cfg.opt.pop_size} gen={cfg.opt.n_gen} "
          f"target_year={cfg.opt.target_year}")
    print(f"Cycles: {', '.join(cfg.cycles)}")
    print("=" * 78)

    results = {}
    for cyc, fname in cfg.cycles.items():
        if not os.path.exists(fname):
            print(f"  [skip] {cyc}: data file '{fname}' not found")
            continue
        print(f"\n>>> Optimizing {cyc} ...", flush=True)
        df = pd.read_csv(fname)
        res = run_cycle(cyc, df, cfg)
        results[cyc] = res
        print(f"    done in {res.runtime_s}s | {res.n_pareto} Pareto pts | "
              f"HV_final={res.hv_trajectory[-1]:.4f} | "
              f"HV_gain_last20%={res.hv_gain_last20:.5f}")

        # per-cycle outputs
        cdir = os.path.join(cfg.out.base_dir, cyc)
        os.makedirs(cdir, exist_ok=True)
        plot_cycle(res, cfg.out, cdir)
        # raw Pareto set
        pd.DataFrame(
            {**{"SCI": res.sci, "net_cost_usd": res.cost},
             **{n: res.X[:, i] for i, (n, _, _) in enumerate(cfg.opt.decision_vars)}}
        ).to_csv(os.path.join(cdir, f"pareto_{cyc}.csv"), index=False)

    if not results:
        print("No cycles ran. Check data file paths in config.CYCLES.")
        sys.exit(1)

    # ---- cross-cycle analysis ----
    summary = summarize_all(results)
    summary.to_csv(os.path.join(cfg.out.base_dir, "strategic_points_summary.csv"),
                   index=False)

    gap = fiscal_information_gap(results, reference_cycle=(
        "WLTC" if "WLTC" in results else list(results)[0]))
    gap.to_csv(os.path.join(cfg.out.base_dir, "fiscal_information_gap.csv"),
               index=False)

    # ---- cross-cycle figures ----
    plot_combined_fronts(results, cfg.out, cfg.out.base_dir)
    plot_fiscal_gap(gap, cfg.out, cfg.out.base_dir)

    # ---- JSON dump of strategic points ----
    sp = {cyc: strategic_points(res) for cyc, res in results.items()}
    with open(os.path.join(cfg.out.base_dir, "strategic_points.json"), "w") as f:
        json.dump(sp, f, indent=2)

    # ---- headline print ----
    print("\n" + "=" * 78)
    print("STRATEGIC POINTS (Maximum Sustainability):")
    for cyc, res in results.items():
        p = strategic_points(res)["Maximum_Sustainability"]
        print(f"  {cyc:6s}  SCI={p['SCI']:.4f}  net_cost=${p['net_cost_usd']:,.0f}")
    print("\nFISCAL INFORMATION GAP (vs reference, Max-Sustainability):")
    print(gap.to_string(index=False))
    print("\nAll outputs in:", os.path.abspath(cfg.out.base_dir))
    print("=" * 78)


if __name__ == "__main__":
    main()
