"""
optimizer.py — NSGA-II engine with convergence diagnostics
==========================================================
Runs the optimization for a single cycle and computes the convergence metrics
the reviewers asked for (hypervolume trajectory, plus final spread proxy).
Returns a structured ``CycleResult`` consumed by policy_analysis and plotting.
"""

from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np

from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.termination import get_termination
from pymoo.optimize import minimize
from pymoo.indicators.hv import HV

from problem import FeebateProblem


@dataclass
class CycleResult:
    cycle: str
    seed: int
    F: np.ndarray             # objective values (minimization space)
    X: np.ndarray             # decision variables
    hv_trajectory: np.ndarray  # normalized hypervolume per generation
    runtime_s: float
    n_pareto: int
    obj_names: list
    obj_senses: list
    history_F: List[np.ndarray]  # non-dominated objective set per generation

    # convenience: SCI and cost in natural (human) orientation
    @property
    def sci(self):
        # objective 0 assumed "max SCI" stored as -SCI
        return -self.F[:, 0] if self.obj_senses[0] == "max" else self.F[:, 0]

    @property
    def cost(self):
        return self.F[:, 1]

    @property
    def hv_gain_last20(self):
        n = len(self.hv_trajectory)
        if n < 5:
            return float("nan")
        return float(self.hv_trajectory[-1] - self.hv_trajectory[int(0.8 * n)])


def _hv_trajectory(history):
    """Normalized hypervolume per generation, robust to scale."""
    allF = np.vstack([h.opt.get("F") for h in history])
    lo = allF.min(axis=0)
    hi = allF.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    ref = np.ones(allF.shape[1]) * 1.05
    hv = HV(ref_point=ref)
    traj = []
    for h in history:
        Fg = (h.opt.get("F") - lo) / span
        traj.append(hv(Fg))
    return np.array(traj)


def run_cycle(cycle_name: str, df_vehicles, cfg) -> CycleResult:
    import time
    problem = FeebateProblem(df_vehicles, cfg)
    algorithm = NSGA2(pop_size=cfg.opt.pop_size)
    termination = get_termination("n_gen", cfg.opt.n_gen)

    t0 = time.time()
    res = minimize(problem, algorithm, termination,
                   seed=cfg.opt.seed, save_history=cfg.opt.save_history,
                   verbose=cfg.opt.verbose)
    dt = time.time() - t0

    hv_traj = _hv_trajectory(res.history) if cfg.opt.save_history else np.array([])

    return CycleResult(
        cycle=cycle_name,
        seed=cfg.opt.seed,
        F=np.atleast_2d(res.F),
        X=np.atleast_2d(res.X),
        hv_trajectory=hv_traj,
        runtime_s=round(dt, 1),
        n_pareto=len(res.F),
        obj_names=[o.name for o in cfg.objectives],
        obj_senses=[o.sense for o in cfg.objectives],
        history_F=[np.asarray(h.opt.get("F"), dtype=float) for h in res.history],
    )
