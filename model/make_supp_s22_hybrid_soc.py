"""Supplementary Table S22: hybrid state of charge and charge-balance correction (t3 AMESim runs)."""
from pathlib import Path
import numpy as np, pandas as pd
import make_fig3_energy_by_state as m
from config import CYCLES_V3
OUT = Path(__file__).resolve().parents[1] / "results" / "supplementary_r3"
COEF = {"Gasoline HEV": 280.0, "CNG HEV": 254.0}        # g fuel per kWh of net battery energy
DENS = {"Gasoline HEV": 750.3, "CNG HEV": 734.0}        # g/L and g/m3 (inventory basis)
inv = {c: pd.read_csv(f).set_index("name")["initial_fuel_consumption"] for c, f in CYCLES_V3.items()}
rows = []
for tech, runs in m.HEV_EXP.items():
    for cyc, p in runs.items():
        t, col = m.read_results(m.RC / p)
        v = col(r"v5@vehicle"); dist = np.trapezoid(v, t) / 1000
        soc = col(r"state of charge")
        dE = np.trapezoid(-col(r"duplicate of current at port 3") * col(r"Vplus@battery"), t) / 3.6e6   # discharge > 0
        f = col(r"total fuel consumption \[g\]"); g = f[-1] - f[0]
        corr = g + COEF[tech] * dE
        rows.append(dict(technology=tech, cycle=cyc, distance_km=dist, soc_initial_pct=soc[0], soc_final_pct=soc[-1],
                         net_battery_energy_kWh=dE, fuel_raw_g=g, fuel_raw_per100km=100 * g / dist / DENS[tech],
                         coefficient_g_per_kWh=COEF[tech], fuel_corrected_per100km=100 * corr / dist / DENS[tech],
                         inventory_value=inv[cyc][tech],
                         unit="L/100 km" if tech == "Gasoline HEV" else "m3/100 km"))
d = pd.DataFrame(rows); d.round(4).to_csv(OUT / "S22_hybrid_soc_charge_balance.csv", index=False)
print(d.round(3).to_string(index=False))
