"""
policy_analysis.py — Strategic-point extraction & cross-cycle policy analysis
============================================================================
Turns raw Pareto fronts into the policy-relevant quantities used in the paper:
the three strategic points (Maximum Sustainability, Optimal Compromise/knee,
Maximum Profit) per cycle, and the cross-cycle "Fiscal Information Gap".
"""

from typing import Dict
import numpy as np
import pandas as pd


def _knee_index(sci, cost):
    """Knee = point maximizing normalized (sci_up - cost_down)."""
    s = (sci - sci.min()) / (np.ptp(sci) + 1e-12)
    c = (cost - cost.min()) / (np.ptp(cost) + 1e-12)
    return int(np.argmax(s - c))


def strategic_points(result) -> Dict[str, dict]:
    sci, cost, X = result.sci, result.cost, result.X
    idx = {
        "Maximum_Sustainability": int(np.argmax(sci)),
        "Optimal_Compromise":     _knee_index(sci, cost),
        "Maximum_Profit":         int(np.argmin(cost)),
    }
    pts = {}
    for name, i in idx.items():
        pts[name] = {
            "SCI": float(sci[i]),
            "net_cost_usd": float(cost[i]),
            "params": {n: float(v) for n, v in zip(
                [vn for vn, _, _ in result_decision_vars(result)], X[i])},
        }
    return pts


def result_decision_vars(result):
    # decision-variable names are not stored on CycleResult; recover from X width
    # using the canonical names. Kept here to avoid a hard import cycle.
    names = ["initial_subsidy_pivot", "fuel_subsidy_pivot", "penalty_rate"]
    return [(n, None, None) for n in names[:result.X.shape[1]]]


def summarize_all(results: Dict[str, "CycleResult"]) -> pd.DataFrame:
    """Tidy per-cycle, per-strategic-point table."""
    rows = []
    for cyc, res in results.items():
        pts = strategic_points(res)
        for pname, p in pts.items():
            row = {"cycle": cyc, "strategic_point": pname,
                   "SCI": round(p["SCI"], 4),
                   "net_cost_usd": round(p["net_cost_usd"]),
                   "n_pareto": res.n_pareto,
                   "hv_final": round(float(res.hv_trajectory[-1]), 4) if len(res.hv_trajectory) else None,
                   "hv_gain_last20pct": round(res.hv_gain_last20, 5) if len(res.hv_trajectory) else None,
                   "runtime_s": res.runtime_s}
            row.update({f"param_{k}": round(v, 3) for k, v in p["params"].items()})
            rows.append(row)
    return pd.DataFrame(rows)


def fiscal_information_gap(results: Dict[str, "CycleResult"],
                          reference_cycle="WLTC",
                          point="Maximum_Sustainability") -> pd.DataFrame:
    """
    The headline finding: how the net fiscal expectation changes when the
    evaluation baseline switches from the global cycle to each indigenous cycle,
    at a chosen strategic point.
    """
    base_cost = strategic_points(results[reference_cycle])[point]["net_cost_usd"]
    rows = []
    for cyc, res in results.items():
        c = strategic_points(res)[point]["net_cost_usd"]
        rows.append({"cycle": cyc, "net_cost_usd": round(c),
                     "gap_vs_reference_usd": round(c - base_cost),
                     "reference": reference_cycle, "point": point})
    return pd.DataFrame(rows).sort_values("cycle").reset_index(drop=True)
