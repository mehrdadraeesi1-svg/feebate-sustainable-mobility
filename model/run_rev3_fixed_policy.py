"""Revision 3 — fixed-policy run on all cycles and weightings (Issues 1-3).

Policy: rebate_pivot = 10,000 USD per SCI unit, fuel_pivot = 0.5, fee_rate = 1.0,
rebate cap 30% of price, fee cap 30% of price (scenario assumption; 10/20% as
sensitivity), fee threshold = lifetime TCE of the baseline gasoline car in the
same cycle, base (baseline-car) pivot, 15,000 km/year.
Existing energy subsidies from ../baseline_subsidy_rates.json in both runs.
Outputs: ../results/rev3_fixed_policy/
"""
import argparse
from pathlib import Path
import pandas as pd

from config import CYCLES
from policy_model_v3 import (FeebatePolicy, MarketSettings, build_technology_table,
                             paired_assessment, load_rates)

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results" / "rev3_fixed_policy"
INVENTORY_V3 = {c: f"inventory_v3/vehicle_{c}.csv" for c in CYCLES}
WEIGHTS = {"Balanced": (0.4, 0.4, 0.2), "Economy-Focused": (0.7, 0.2, 0.1),
           "Environment-Focused": (0.2, 0.7, 0.1)}
POLICY = FeebatePolicy(rebate_pivot=10000, fuel_pivot=0.5, fee_rate=1.0)


def main():
    global OUT, CYCLES
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", choices=["r2", "v3"], default="r2")
    args = ap.parse_args()
    if args.inventory == "v3":
        CYCLES = INVENTORY_V3
        OUT = OUT.parent / "rev3_fixed_policy_inventory_v3"
    OUT.mkdir(parents=True, exist_ok=True)
    rates = load_rates(HERE.parent / "baseline_subsidy_rates.json")
    ms = MarketSettings()
    summary, techs = [], []
    for scen, w in WEIGHTS.items():
        for cyc, fn in CYCLES.items():
            tt = build_technology_table(pd.read_csv(HERE / fn), rates, w, ms)
            pol, base, rec = paired_assessment(tt, POLICY, ms)
            t = pol.technology.assign(scenario=scen, cycle=cyc,
                                      share_baseline_target_year=base.technology["share_target_year"].values)
            techs.append(t)
            top = t.sort_values("share_target_year", ascending=False)
            summary.append({"scenario": scen, "cycle": cyc,
                            "top_technology": top.iloc[0]["model"],
                            "top_share_pct": 100 * top.iloc[0]["share_target_year"],
                            "second_technology": top.iloc[1]["model"],
                            "second_share_pct": 100 * top.iloc[1]["share_target_year"],
                            "highest_SCI_technology": t.loc[t["SCI_pre_transfer"].idxmax(), "model"],
                            **{k: (v / 1e9 if k.endswith("_pv") else v) for k, v in rec.items()}})
    s = pd.DataFrame(summary).rename(columns=lambda c: c.replace("_pv", "_pv_bn_usd"))
    s.to_csv(OUT / "summary.csv", index=False)

    # Fee-cap sensitivity (Balanced weighting).
    caps = []
    for cap in (0.10, 0.20, 0.30):
        for cyc, fn in CYCLES.items():
            tt = build_technology_table(pd.read_csv(HERE / fn), rates, WEIGHTS["Balanced"], ms)
            p = FeebatePolicy(POLICY.rebate_pivot, POLICY.fuel_pivot, POLICY.fee_rate,
                              fee_cap_share=cap)
            pol, base, rec = paired_assessment(tt, p, ms)
            caps.append({"fee_cap_share": cap, "cycle": cyc,
                         "n_technologies_at_fee_cap": int((pol.technology["fee_share_of_price"] >= cap - 1e-9).sum()),
                         **{k: (v / 1e9 if k.endswith("_pv") else v) for k, v in rec.items()}})
    pd.DataFrame(caps).to_csv(OUT / "fee_cap_sensitivity.csv", index=False)

    # EV distance to the rebate threshold, by SCI pillar (baseline car pillars are 0).
    t = pd.concat(techs)
    ev = t[t["model"] == "EV"][["scenario", "cycle", "pillar_consumer", "pillar_environment",
                                "pillar_government", "SCI_pre_transfer"]].copy()
    ev["sum_of_pillars"] = ev[["pillar_consumer", "pillar_environment", "pillar_government"]].sum(1)
    ev["gap_to_rebate_threshold"] = -ev["sum_of_pillars"].clip(upper=0)
    ev.to_csv(OUT / "ev_pillar_decomposition.csv", index=False)
    pd.concat(techs).to_csv(OUT / "technology_detail.csv", index=False)
    (OUT / "ASSUMPTIONS.txt").write_text(__doc__ + "\nExisting rates: " + str(rates) + "\n", encoding="utf-8")
    pd.set_option("display.width", 250)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
