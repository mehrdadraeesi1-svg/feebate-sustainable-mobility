"""
problem.py — Multi-objective problem definition
================================================
Wraps the project's own simulation pipeline
(``simulate_fleet_evolution_with_dual_feebate`` + ``compute_net_cost_to_government``)
in a generic pymoo ``Problem``. The number of variables and objectives is taken
from ``config`` so the same class supports 2- or 3-objective extensions without
modification.

The simulation logic itself is NOT reimplemented here — it is imported from the
existing modules, so results remain identical to the single-cycle code.
"""

import numpy as np
from pymoo.core.problem import Problem

# Import the user's existing, validated pipeline.
from fleet_simulation import simulate_fleet_evolution_with_dual_feebate
from fiscal_accounting import compute_net_cost_to_government


class FeebateProblem(Problem):
    """Generic, config-driven feebate optimization problem."""

    def __init__(self, df_vehicles, cfg):
        self.cfg = cfg
        self.df_vehicles = df_vehicles
        self.var_names = [n for n, _, _ in cfg.opt.decision_vars]
        self.objectives = cfg.objectives
        super().__init__(
            n_var=cfg.opt.n_var,
            n_obj=len(cfg.objectives),
            n_constr=0,
            xl=cfg.opt.xl,
            xu=cfg.opt.xu,
        )

    # ---- one simulation -> a result "bundle" the objective extractors read ----
    def _simulate(self, x):
        params = dict(zip(self.var_names, x))
        sci_df, fleet_df, subsidy_df, gov_income_df, penalty_df = \
            simulate_fleet_evolution_with_dual_feebate(
                self.df_vehicles,
                feebate_mode=self.cfg.opt.feebate_mode,
                **params,
            )
        net_cost_df = compute_net_cost_to_government(subsidy_df, gov_income_df, penalty_df)
        return {
            "sci_df": sci_df, "fleet_df": fleet_df, "subsidy_df": subsidy_df,
            "gov_income_df": gov_income_df, "penalty_df": penalty_df,
            "net_cost_df": net_cost_df, "target_year": self.cfg.opt.target_year,
            "params": params,
        }

    def _evaluate(self, X, out, *args, **kwargs):
        F = []
        for x in X:
            try:
                bundle = self._simulate(x)
                row = []
                for obj in self.objectives:
                    val = obj.extractor(bundle)
                    # convert to minimization
                    row.append(-val if obj.sense == "max" else val)
                F.append(row)
            except Exception:
                # heavy penalty for an infeasible / failed evaluation
                F.append([1e9] * self.n_obj)
        out["F"] = np.array(F)
