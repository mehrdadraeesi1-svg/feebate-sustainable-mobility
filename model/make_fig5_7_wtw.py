"""R3 Figures 5-7: WTW energy, CO2 and criteria pollutants from inventory_v3.

Emissions are read from inventory_v3/vehicle_<cycle>.csv (the inventory used by the policy model).
WTW energy is rebuilt with the same rules as rebuild_inventory_v3.py:
conventional = affine fit A + B*FC of the GREET 'Total Energy' row; hybrids = A_conv + B_conv*FC;
EV = kWh_at_plug * 3.6 * GRID_PRIMARY_RATIO; FCHEV = mean(E/FC over TDC-1..3) * FC.
"""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rebuild_inventory_v3 as rb
from config import CYCLES_V3

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "figures_v3"; OUT.mkdir(exist_ok=True)
CYC = ["WLTC", "TDC-1", "TDC-2", "TDC-3"]
VEH = ["Gasoline", "CNG", "LPG", "Gasoline HEV", "CNG HEV", "EV", "FCHEV"]
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]; HATCH = ["", "//", "..", "xx"]


def wtw_energy():
    src = rb.load_export(); fc = rb.fuel_use(); fc0 = rb.fuel_use(rb.FIT_DIR)
    E, diag = {}, []
    fits = {}
    for veh in ("Gasoline", "CNG", "LPG"):
        x = np.array([fc0[(veh, c)] for c in CYC]); y = np.array([rb.wtw_mj_per_km(src, veh, c) for c in CYC])
        B, A = np.polyfit(x, y, 1); fits[veh] = (A, B)
        diag.append(dict(pathway=veh, A=A, B=B, R2=1 - ((y - A - B * x) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
        for c in CYC: E[(veh, c)] = A + B * fc[(veh, c)]
    for hyb, ref in rb.HYBRID_REF.items():
        A, B = fits[ref]
        for c in CYC: E[(hyb, c)] = A + B * fc[(hyb, c)]
    for c in CYC: E[("EV", c)] = fc[("EV", c)] / 100 / rb.CHARGING_EFFICIENCY * 3.6 * rb.GRID_PRIMARY_RATIO
    k = np.mean([rb.wtw_mj_per_km(src, "FCHEV", c) / fc0[("FCHEV", c)] for c in ("TDC-1", "TDC-2", "TDC-3")])
    for c in CYC: E[("FCHEV", c)] = k * fc[("FCHEV", c)]
    return E, pd.DataFrame(diag)


def main():
    E, diag = wtw_energy()
    rows = []
    for c, f in CYCLES_V3.items():
        for r in pd.read_csv(f).to_dict("records"):
            rows.append(dict(cycle=c, vehicle=r["name"], energy_mj_per_km=E[(r["name"], c)],
                             co2_g_per_km=r["co2_emissions"] * 1000, nox_mg_per_km=r["nox_emissions"],
                             sox_mg_per_km=r["sox_emissions"], pm25_mg_per_km=r["pm25_emissions"],
                             co_g_per_km=r["co_emissions"]))
    d = pd.DataFrame(rows); d.round(4).to_csv(OUT / "Fig5_7_WTW_values.csv", index=False)
    diag.to_csv(OUT / "data" / "Fig5_energy_fit_diagnostics.csv", index=False)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})

    def draw(ax, col, label):
        p = d.pivot(index="vehicle", columns="cycle", values=col).loc[VEH, CYC]
        x = np.arange(len(VEH)); w = .19
        for i, c in enumerate(CYC):
            ax.bar(x + (i - 1.5) * w, p[c], w, label=c, color=COLORS[i], hatch=HATCH[i], edgecolor="black", linewidth=.35)
        ax.set_xticks(x); ax.set_xticklabels([v.replace(" ", "\n") for v in VEH]); ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.25); ax.set_axisbelow(True)

    def save(fig, name):
        for ext in ("png", "pdf", "svg", "eps"): fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight")
        plt.close(fig)
    for col, lab, name in [("energy_mj_per_km", "WTW total energy (MJ/km)", "Fig5_WTW_energy"),
                           ("co2_g_per_km", "WTW total CO$_2$ (g/km)", "Fig6_WTW_CO2")]:
        fig, ax = plt.subplots(figsize=(8, 4.2)); draw(ax, col, lab)
        ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False); fig.tight_layout(); save(fig, name)
    fig, axs = plt.subplots(2, 2, figsize=(10, 7.4))
    for ax, col, lab, L in zip(axs.flat, ["nox_mg_per_km", "sox_mg_per_km", "pm25_mg_per_km", "co_g_per_km"],
                               ["NO$_x$ (mg/km)", "SO$_x$ (mg/km)", "PM$_{2.5}$ (mg/km)", "CO (g/km)"], "abcd"):
        draw(ax, col, lab); ax.set_title(f"({L}) WTW {lab.split(' (')[0]}")
    fig.legend(*axs.flat[0].get_legend_handles_labels(), ncol=4, loc="upper center", frameon=False)
    fig.tight_layout(rect=[0, 0, 1, .94]); save(fig, "Fig7_WTW_pollutants")
    print(diag.round(4).to_string(index=False))
    print(d.pivot(index="vehicle", columns="cycle", values="energy_mj_per_km").loc[VEH, CYC].round(2).to_string())
    print(d.pivot(index="vehicle", columns="cycle", values="co2_g_per_km").loc[VEH, CYC].round(0).to_string())


if __name__ == "__main__":
    main()
