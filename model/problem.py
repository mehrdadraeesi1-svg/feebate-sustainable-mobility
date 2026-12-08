"""
problem.py — Multi-objective feebate problem (revision 3)
=========================================================
Objectives: maximise the sales-weighted PRE-TRANSFER fleet SCI in the target
year; minimise the incremental PV cost to government relative to the same
fleet simulation without the feebate (existing energy subsidies present in
both runs).  See policy_model_v3.py for the model definition.

The baseline (no-feebate) run does not depend on the decision variables, so it
is computed once per cycle and reused for every evaluation.
"""

import numpy as np
import pandas as pd
from pymoo.core.problem import Problem

from policy_model_v3 import (FeebatePolicy, MarketSettings, build_technology_table,
                             paired_assessment, simulate, load_rates, fast_objectives)


class FeebateProblem(Problem):
    """Config-driven feebate optimisation problem."""

    def __init__(self, df_vehicles, cfg):
        self.cfg = cfg
        self.df_vehicles = df_vehicles
        self.var_names = [n for n, _, _ in cfg.opt.decision_vars]
        self.objectives = cfg.objectives
        self.market = MarketSettings(start_year=cfg.opt.start_year,
                                     end_year=cfg.opt.target_year)
        rates = load_rates(cfg.opt.existing_rates_path)
        self.tt = build_technology_table(df_vehicles, rates, cfg.opt.sci_weights, self.market)
        self.baseline = simulate(self.tt, None, self.market)
        super().__init__(n_var=cfg.opt.n_var, n_obj=len(cfg.objectives), n_constr=0,
                         xl=cfg.opt.xl, xu=cfg.opt.xu)

    def policy_from_x(self, x) -> FeebatePolicy:
        p = dict(zip(self.var_names, map(float, x)))
        return FeebatePolicy(rebate_pivot=p["rebate_pivot"], fuel_pivot=p["fuel_pivot"],
                             fee_rate=p["fee_rate"],
                             rebate_cap_share=self.cfg.opt.rebate_cap_share,
                             fee_cap_share=self.cfg.opt.fee_cap_share,
                             fee_threshold_usd=self.cfg.opt.fee_threshold_usd,
                             fee_threshold_mode=self.cfg.opt.fee_threshold_mode)

    def _simulate(self, x):
        pol, base, rec = paired_assessment(self.tt, self.policy_from_x(x),
                                           self.market, self.baseline)
        return {"fleet_df": pol.fleet, "technology_df": pol.technology,
                "fiscal_df": pol.fiscal, "reconciliation": rec,
                "net_cost_usd": rec["incremental_cost_pv"],
                "target_year": self.cfg.opt.target_year,
                "params": dict(zip(self.var_names, map(float, x)))}

    def _evaluate(self, X, out, *args, **kwargs):
        F = []
        names = [o.name for o in self.objectives]
        fast = names == ["avg_SCI_target_year", "net_cost_to_gov_usd"]
        for x in X:
            if fast:      # default bi-objective problem: numpy-only path (tested equal)
                sci, cost = fast_objectives(self.tt, self.policy_from_x(x), self.market, self.baseline)
                F.append([-sci, cost]); continue
            bundle = self._simulate(x)          # failures must surface, not be hidden
            F.append([-obj.extractor(bundle) if obj.sense == "max" else obj.extractor(bundle)
                      for obj in self.objectives])
        out["F"] = np.array(F)
