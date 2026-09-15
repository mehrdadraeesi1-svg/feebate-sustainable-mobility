"""
config.py — Central configuration for the Feebate Optimization Framework
========================================================================
All run-time settings live here so that experiments are reproducible and the
rest of the framework contains no magic numbers. Edit this file (or override
fields programmatically) rather than touching the engine.

Design notes
------------
* Cycles are data-driven: add a new driving cycle by adding one entry to
  ``CYCLES`` — no other file needs to change.
* The optimization budget, decision-variable bounds, objectives, and the
  strategic-point definitions are all declared here, so the framework can be
  re-tuned or extended without editing the solver.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Callable
import numpy as np


# ---------------------------------------------------------------------------
# Driving cycles  (add new cycles here — the framework loops over this dict)
# ---------------------------------------------------------------------------
CYCLES: Dict[str, str] = {
    "TDC-2": "vehicle_TDC-2 -sci.csv",
    "TDC-3": "vehicle_TDC-3 - sci.csv",
}


# ---------------------------------------------------------------------------
# Optimization settings
# ---------------------------------------------------------------------------
@dataclass
class OptimizationConfig:
    # NSGA-II budget. The manuscript reports pop=200, n_gen=150.
    pop_size: int = 200
    n_gen: int = 150
    seed: int = 1
    save_history: bool = True          # required for convergence diagnostics
    verbose: bool = False

    target_year: int = 2039
    feebate_mode: str = "market"

    # Decision variables: (name, lower, upper)
    decision_vars: List[Tuple[str, float, float]] = field(default_factory=lambda: [
        ("initial_subsidy_pivot", 1000.0, 50000.0),
        ("fuel_subsidy_pivot",       0.0,     0.95),
        ("penalty_rate",            0.25,     5.0),
    ])

    @property
    def n_var(self) -> int:
        return len(self.decision_vars)

    @property
    def xl(self) -> np.ndarray:
        return np.array([lo for _, lo, _ in self.decision_vars])

    @property
    def xu(self) -> np.ndarray:
        return np.array([hi for _, _, hi in self.decision_vars])


# ---------------------------------------------------------------------------
# Objectives
# ---------------------------------------------------------------------------
# Each objective: name, "min"/"max", and a callable(result_bundle) -> float.
# The framework converts everything to minimization internally.
# result_bundle is the dict returned by the simulation wrapper (see problem.py).
@dataclass
class Objective:
    name: str
    sense: str                     # "min" or "max"
    extractor: Callable           # (bundle) -> float


def _avg_sci(bundle):
    fleet_df = bundle["fleet_df"]
    yr = bundle["target_year"]
    target = fleet_df[fleet_df["year"] == yr]
    total = target["vehicles"].sum()
    if total <= 0:
        raise ValueError(f"No vehicles available for fleet SCI in {yr}")
    return float((target["SCI"] * target["vehicles"]).sum() / total)


def _net_cost(bundle):
    return bundle["net_cost_df"]["net_cost_usd"].sum()


# Default bi-objective problem (maximize SCI, minimize net cost) — matches paper.
OBJECTIVES: List[Objective] = [
    Objective("avg_SCI_target_year", "max", _avg_sci),
    Objective("net_cost_to_gov_usd", "min", _net_cost),
    # To extend to 3 objectives, append e.g.:
    # Objective("ev_share_target", "max", lambda b: _share(b, "EV")),
]


# ---------------------------------------------------------------------------
# Strategic points extracted from each Pareto front
# ---------------------------------------------------------------------------
# Defined generically over (sci, cost) arrays so new objectives don't break them.
STRATEGIC_POINTS = {
    "Maximum_Sustainability": "argmax_sci",
    "Optimal_Compromise":     "knee",
    "Maximum_Profit":         "argmin_cost",
}


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
@dataclass
class OutputConfig:
    base_dir: str = "framework_results"
    dpi: int = 300
    save_vector: bool = True           # also export EPS/SVG
    palette: Dict[str, str] = field(default_factory=lambda: {
        "WLTC": "#D55E00", "TDC-1": "#0072B2",
        "TDC-2": "#E69F00", "TDC-3": "#009E73",
    })


# Single object the whole framework reads from
@dataclass
class FrameworkConfig:
    cycles: Dict[str, str] = field(default_factory=lambda: dict(CYCLES))
    opt: OptimizationConfig = field(default_factory=OptimizationConfig)
    out: OutputConfig = field(default_factory=OutputConfig)
    objectives: List[Objective] = field(default_factory=lambda: list(OBJECTIVES))


# A convenience preset for quick smoke-tests (small budget)
def quick_test_config() -> FrameworkConfig:
    cfg = FrameworkConfig()
    cfg.opt.pop_size = 40
    cfg.opt.n_gen = 15
    return cfg
