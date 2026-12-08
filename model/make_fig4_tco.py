"""R3 Figure 4 and Tables 4-5: per-vehicle cumulative TCO (no additional feebate).

Main  ('consumer'):  existing fuel-subsidy rates (baseline_subsidy_rates.json) applied, as in the
                     SCI consumer pillar and the buyer-choice model of policy_model_v3.
Supp. ('resource'):  no fuel subsidy (fuel at the unsubsidised price), i.e. the R2 basis.
Both: inventory_v3, 15,000 km/yr, 15 years, 6 % discount, one-off insurance factor removed.
Every annual flow is checked against Car.calculate_tco.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from car_model_optimized import Car
from config import CYCLES_V3
from policy_model_v3 import MarketSettings

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures_v3"; OUT.mkdir(exist_ok=True)
RATES = json.loads((HERE.parent / "baseline_subsidy_rates.json").read_text(encoding="utf-8-sig"))
MS = MarketSettings()
L, R, VKT = MS.vehicle_life_years, MS.discount_rate, MS.annual_vkt
COLORS = {"Gasoline": "#777777", "EV": "#0072B2", "CNG": "#E69F00", "Gasoline HEV": "#009E73",
          "CNG HEV": "#56B4E9", "FCHEV": "#D55E00", "LPG": "#CC79A7"}


def run(variant):
    totals, annual, traces = [], [], []
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.2), sharex=True, sharey=True)
    for ax, (cycle, f) in zip(axes.flat, CYCLES_V3.items()):
        for row in pd.read_csv(f).to_dict("records"):
            s = RATES[row["model"]] if variant == "consumer" else 0.0
            row.update(annual_vkt=VKT, initial_subsidy=0, fuel_subsidy=s)
            car = Car(**row)
            traj = car.calculate_tco(L, 0.0, R)
            dist = 0; sums = dict(fuel=0., maintenance=0., insurance=0., battery=0.)
            for j in range(L):
                dist += VKT
                g = car.fuel_increase_rate[min(j, len(car.fuel_increase_rate) - 1)]
                comp = {"fuel": car.fuel_price * car.initial_fuel_consumption * (1 + g) * VKT / 100 * (1 - s),
                        "maintenance": car.maintenance_cost_per_km * (1 + car.repair_percentage) * VKT,
                        "insurance": car.insurance_cost,
                        "battery": (car.predict_battery_cost(2024 + j) * car.battery_capacity
                                    if car.fuel_type == "Electricity" and dist >= car.displacment_battery_replace else 0.)}
                disc = {k: v / (1 + R) ** j for k, v in comp.items()}
                np.testing.assert_allclose(sum(disc.values()), traj[j + 1] - traj[j], rtol=1e-10)
                annual.append(dict(cycle=cycle, vehicle=car.name, year=j + 1, **disc))
                for k, v in disc.items(): sums[k] += v
                if dist >= car.displacment_battery_replace: dist = 0
            np.testing.assert_allclose(car.price + sum(sums.values()), traj[-1], rtol=1e-12)
            totals.append(dict(cycle=cycle, vehicle=car.name, purchase=car.price, **sums, total=traj[-1]))
            traces += [dict(cycle=cycle, vehicle=car.name, year=i, tco_usd=x) for i, x in enumerate(traj)]
            ax.plot(range(L + 1), np.array(traj) / 1000, color=COLORS[car.name], label=car.name, lw=1.5)
        ax.set_title(cycle); ax.grid(alpha=.25); ax.tick_params(axis="x", labelbottom=True)
    for ax in axes[1]: ax.set_xlabel("Ownership year")
    for ax in axes[:, 0]: ax.set_ylabel("Cumulative TCO (thousand USD)")
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0, 1, .92])
    tag = "" if variant == "consumer" else "_S_unsubsidised"
    for ext in ("png", "pdf", "svg", "eps"):
        fig.savefig(OUT / f"Fig4_TCO{tag}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    data = pd.DataFrame(totals); data.round(2).to_csv(OUT / f"Fig4_tco_components{tag}.csv", index=False)
    pd.DataFrame(annual).round(3).to_csv(OUT / f"Fig4_tco_annual{tag}.csv", index=False)
    pd.DataFrame(traces).round(2).to_csv(OUT / f"Fig4_tco_trajectories{tag}.csv", index=False)
    wide = data.pivot(index="vehicle", columns="cycle", values="total")[list(CYCLES_V3)]
    t4 = (wide / wide.loc["Gasoline"] - 1) * 100
    t5 = (wide.div(wide.WLTC, axis=0) - 1) * 100
    t4.round(1).to_csv(OUT / f"Table4_TCO_vs_gasoline{tag}.csv")
    t5.drop(columns="WLTC").round(1).to_csv(OUT / f"Table5_TCO_vs_WLTC{tag}.csv")
    print(f"== {variant}"); print((wide / 1000).round(2).to_string()); print(t4.round(1).to_string()); print(t5.drop(columns='WLTC').round(1).to_string())


if __name__ == "__main__":
    for v in ("consumer", "resource"): run(v)
