"""Issue 6: carbon-value sweep (USD 10-250 per t CO2, 2024 USD) for every weighting and cycle.

Reports pre-transfer SCI ranking, the first technology, switching values, and the
2039 shares at the fixed main policy.  Reference points: USD 20 (central, this study),
USD 51 (IWG interim, 2020 USD), ~USD 230 (US EPA 2023 central USD 190 in 2020 USD -> 2024 USD).
Also writes the effective influence of each SCI pillar (range across technologies).
Outputs: ../results/rev3_carbon_sweep/
"""
from pathlib import Path
import numpy as np, pandas as pd
from config import CYCLES_V3
from policy_model_v3 import MarketSettings, build_technology_table, paired_assessment, load_rates
from run_rev3_fixed_policy import WEIGHTS, POLICY

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "rev3_carbon_sweep"
PRICES = [10, 20, 35, 50, 75, 100, 125, 150, 190, 230, 250]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rates = load_rates(HERE.parent / "baseline_subsidy_rates.json"); ms = MarketSettings()
    rows, infl = [], []
    for scen, w in WEIGHTS.items():
        for cyc, fn in CYCLES_V3.items():
            base = pd.read_csv(fn)
            for p in PRICES:
                d = base.copy(); d["co2_cost"] = p / 1000.0        # USD per kg
                tt = build_technology_table(d, rates, w, ms)
                pol, _, rec = paired_assessment(tt, POLICY, ms)
                tech = pol.technology.set_index("model")
                order = tech["SCI_pre_transfer"].sort_values(ascending=False)
                share = tech["share_target_year"].sort_values(ascending=False)
                r = {"scenario": scen, "cycle": cyc, "carbon_usd_t": p,
                     "rank1_SCI": order.index[0], "rank2_SCI": order.index[1],
                     "top_share_2039": share.index[0], "top_share_pct": 100 * share.iloc[0],
                     "incremental_cost_bn": rec["incremental_cost_pv"] / 1e9}
                for m in tech.index:
                    r[f"SCI_{m}"] = tech.loc[m, "SCI_pre_transfer"]; r[f"share_{m}"] = tech.loc[m, "share_target_year"]
                rows.append(r)
                if p == 20:
                    rng = np.ptp(tt.pillars, axis=0); tot = rng.sum()
                    infl.append({"scenario": scen, "cycle": cyc, "w_consumer": w[0], "w_environment": w[1], "w_government": w[2],
                                 "range_consumer": rng[0], "range_environment": rng[1], "range_government": rng[2],
                                 "effective_share_consumer": rng[0] / tot, "effective_share_environment": rng[1] / tot,
                                 "effective_share_government": rng[2] / tot})
    r = pd.DataFrame(rows); r.to_csv(OUT / "carbon_sweep.csv", index=False)
    pd.DataFrame(infl).to_csv(OUT / "pillar_effective_influence.csv", index=False)
    # switching values: first price at which rank-1 technology changes from the USD 20 result
    sw = []
    for (scen, cyc), g in r.groupby(["scenario", "cycle"]):
        g = g.sort_values("carbon_usd_t"); ref = g[g.carbon_usd_t == 20].iloc[0]
        ev_over_cng = g[g["SCI_EV"] > g["SCI_ICE_CNG"]].carbon_usd_t.min()
        ev_first = g[g["rank1_SCI"] == "EV"].carbon_usd_t.min()
        change = g[(g.carbon_usd_t > 20) & (g.rank1_SCI != ref.rank1_SCI)].carbon_usd_t.min()
        sw.append({"scenario": scen, "cycle": cyc, "rank1_at_20": ref.rank1_SCI, "first_change_usd_t": change,
                   "rank1_at_230": g[g.carbon_usd_t == 230].iloc[0].rank1_SCI,
                   "EV_above_CNG_from_usd_t": ev_over_cng, "EV_first_from_usd_t": ev_first,
                   "EV_share_2039_at_230_pct": 100 * g[g.carbon_usd_t == 230].iloc[0]["share_EV"]})
    sw = pd.DataFrame(sw); sw.to_csv(OUT / "switching_values.csv", index=False)
    pd.set_option("display.width", 250); print(sw.to_string(index=False)); print(pd.DataFrame(infl).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
