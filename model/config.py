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
    "WLTC":  "vehicle_WLTC - sci.csv",
    "TDC-1": "vehicle_TDC-1 -sci.csv",
    "TDC-2": "vehicle_TDC-2 -sci.csv",
    "TDC-3": "vehicle_TDC-3 - sci.csv",
    # "NEDC": "vehicle_NEDC - sci.csv",   # <- example future extension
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

    start_year: int = 2025
    target_year: int = 2039
    # Revision 3: base pivot (baseline car), Balanced weights, 30% rebate cap,
    # existing energy subsidies from the shared JSON file (present in both runs).
    feebate_mode: str = "base"
    sci_weights: Tuple[float, float, float] = (0.4, 0.4, 0.2)
    rebate_cap_share: float = 0.30
    fee_cap_share: float = 0.30
    fee_threshold_usd: "float | None" = None   # explicit threshold overrides the mode
    fee_threshold_mode: str = "fleet_average"   # main; "baseline_car" = supplementary rebate-only variant
    existing_rates_path: str = str(__import__("pathlib").Path(__file__).resolve().parents[1]
                                   / "baseline_subsidy_rates.json")

    # Decision variables: (name, lower, upper)
    decision_vars: List[Tuple[str, float, float]] = field(default_factory=lambda: [
        # Lower bounds are zero so that "no feebate" is inside the search space.
        ("rebate_pivot",   0.0, 50000.0),   # USD per unit SCI above baseline (capped at 30% of price)
        ("fuel_pivot",     0.0,     1.0),   # share of remaining pump bill per unit SCI
        ("fee_rate",       0.0,    20.0),   # USD per USD TCE above threshold; wide so the 30%-of-price fee cap, not the box, binds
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
    # Incremental PV cost to government vs. the same fleet without the feebate.
    return float(bundle["net_cost_usd"])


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
import pathlib as _pl
_HERE = _pl.Path(__file__).resolve().parent
# Revision 3: optimisation reads the rebuilt, energy-consistent inventory (Issue 4).
CYCLES_V3: Dict[str, str] = {c: str(_HERE / "inventory_v3" / f"vehicle_{c}.csv") for c in CYCLES}


@dataclass
class FrameworkConfig:
    cycles: Dict[str, str] = field(default_factory=lambda: dict(CYCLES_V3))
    opt: OptimizationConfig = field(default_factory=OptimizationConfig)
    out: OutputConfig = field(default_factory=OutputConfig)
    objectives: List[Objective] = field(default_factory=lambda: list(OBJECTIVES))


# A convenience preset for quick smoke-tests (small budget)
def quick_test_config() -> FrameworkConfig:
    cfg = FrameworkConfig()
    cfg.opt.pop_size = 40
    cfg.opt.n_gen = 15
    return cfg
