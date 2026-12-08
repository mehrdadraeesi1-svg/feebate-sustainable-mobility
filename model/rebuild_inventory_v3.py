"""Issue 4 (round 3): rebuild the per-km emission inventory from the AMESim energy use.

Diagnosis of the archived GREET export (Result_cycle/LCA_1.csv, per metre):
* Conventional gasoline, CNG and LPG cars: every inventory row is an exact affine
  function of the AMESim fuel use across the four cycles (y = A + B * FC).  A is a
  per-km term independent of fuel (vehicle cycle and per-km tailpipe), B is the
  fuel-pathway intensity per unit of fuel.  These records follow the simulation.
* Hybrids: the export does not follow the hybrid fuel use (TDC-2 gasoline HEV at
  2.59 L/100 km carries 159 g CO2/km).  Rebuilt as A_conv + B_conv * FC_hybrid,
  using the conventional car of the same fuel.
* EV: the export is proportional to its own WTW energy (CO2/MJ constant) but that
  energy does not follow the AMESim kWh (TDC-1 and TDC-2 identical).  Rebuilt from
  intensity per WTW MJ x WTW energy, where
      WTW MJ/km = kWh_battery/km / charging_efficiency * 3.6 * grid_primary_ratio.
* FCHEV: TDC-1, TDC-2 and TDC-3 follow the AMESim H2 use; WLTC duplicates TDC-3.
  Rebuilt as mean(y / FC over TDC-1..3) * FC.

Parameters (to be confirmed by the authors, see INVENTORY_ASSUMPTIONS):
  CHARGING_EFFICIENCY = 1.00  (CSV EV kWh are at-plug: recharge energy incl. charger losses;
                              net battery energy x ~1.22 in all four cycles)
  GRID_PRIMARY_RATIO  = 2.80  MJ primary per MJ delivered at the plug
                              (2022 mix: 91.9% thermal at ~38.6% efficiency,
                               8.1% renewables/hydro at 1.0, ~12% T&D loss)
Outputs: inventory_v3/vehicle_<cycle>.csv, inventory_v3/inventory_audit.csv,
         inventory_v3/fit_diagnostics.csv
"""
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from rebuild_emission_inventory import SOURCE_COLUMNS, SOURCE_ROWS, CYCLE_FILES

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[2] / "Result_cycle" / "LCA_1.csv"
OUT = HERE / "inventory_v3"
CHARGING_EFFICIENCY = 1.00   # CSV EV values are already at-plug energy (AMESim Charge_mode=1 recharge)
GRID_PRIMARY_RATIO = 2.80
TARGETS = list(SOURCE_ROWS)                     # co2, co, nox, pm25, sox (model units)
URBAN_ROWS = {"nox_emissions": ("Urban NOx (kg)", 1e9), "pm25_emissions": ("Urban PM2.5 (kg)", 1e9),
              "sox_emissions": ("Urban SOx (kg)", 1e9), "co_emissions": ("Urban CO (kg)", 1e6)}
CYCLES = ["WLTC", "TDC-1", "TDC-2", "TDC-3"]
HYBRID_REF = {"Gasoline HEV": "Gasoline", "CNG HEV": "CNG"}


def load_export(path=SOURCE):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.reader(fh))
    return pd.DataFrame(rows[1:], columns=rows[0]).set_index("Items").apply(pd.to_numeric, errors="coerce")


def export_value(src, vehicle, cycle, target):
    row, mult, _ = SOURCE_ROWS[target]
    return src.at[row, SOURCE_COLUMNS[(vehicle, cycle)]] * mult


def wtw_mj_per_km(src, vehicle, cycle):
    return src.at["Total Energy (J)", SOURCE_COLUMNS[(vehicle, cycle)]] * 1e3 / 1e6


# Fuel use that the archived GREET export was generated with (before the 2026-11-30
# hybrid/distance update).  Fits are made against these values; the rebuilt
# inventory is then evaluated at the current CSV fuel use.
FIT_DIR = HERE / "csv_backup_pre_hev_update_20261130"


def fuel_use(base=HERE):
    """AMESim fuel/energy use per 100 km by (vehicle name, cycle)."""
    out = {}
    for cyc in CYCLES:
        d = pd.read_csv(base / CYCLE_FILES[cyc]).set_index("name")
        for name, fc in d["initial_fuel_consumption"].items():
            out[(name, cyc)] = float(fc)
    return out


def rebuild(src):
    fc = fuel_use()                     # current values (evaluation)
    fc0 = fuel_use(FIT_DIR) if FIT_DIR.exists() else fc   # values behind the export (fitting)
    new, diag = {}, []
    # Conventional pathways: affine fits.
    fits = {}
    for veh in ("Gasoline", "CNG", "LPG"):
        x = np.array([fc0[(veh, c)] for c in CYCLES])
        for t in TARGETS:
            y = np.array([export_value(src, veh, c, t) for c in CYCLES])
            B, A = np.polyfit(x, y, 1)
            r2 = 1 - ((y - (A + B * x)) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-300)
            fits[(veh, t)] = (A, B)
            diag.append({"pathway": veh, "target": t, "intercept_A": A, "slope_B": B, "R2": r2})
            for c in CYCLES:
                new[(veh, c, t)] = A + B * fc[(veh, c)]                # follows current energy use
    for hyb, ref in HYBRID_REF.items():
        for c in CYCLES:
            for t in TARGETS:
                A, B = fits[(ref, t)]
                new[(hyb, c, t)] = A + B * fc[(hyb, c)]
    # EV: intensity per WTW MJ (constant across the four export columns).
    for t in TARGETS:
        ratios = [export_value(src, "EV", c, t) / wtw_mj_per_km(src, "EV", c) for c in CYCLES]
        intensity = float(np.mean(ratios))
        diag.append({"pathway": "EV", "target": t, "intensity_per_WTW_MJ": intensity,
                     "relative_spread": float(np.ptp(ratios) / max(abs(intensity), 1e-300))})
        for c in CYCLES:
            mj = fc[("EV", c)] / 100 / CHARGING_EFFICIENCY * 3.6 * GRID_PRIMARY_RATIO
            new[("EV", c, t)] = intensity * mj
    # FCHEV: per unit H2 from the three cycles that follow the simulation.
    for t in TARGETS:
        per_unit = float(np.mean([export_value(src, "FCHEV", c, t) / fc0[("FCHEV", c)]
                                  for c in ("TDC-1", "TDC-2", "TDC-3")]))
        diag.append({"pathway": "FCHEV", "target": t, "per_unit_fuel": per_unit})
        for c in CYCLES:
            new[("FCHEV", c, t)] = per_unit * fc[("FCHEV", c)]
    return new, pd.DataFrame(diag), fc


def main():
    OUT.mkdir(exist_ok=True)
    src = load_export()
    new, diag, fc = rebuild(src)
    audit = []
    for cyc in CYCLES:
        d = pd.read_csv(HERE / CYCLE_FILES[cyc])
        for i, name in enumerate(d["name"]):
            for t in TARGETS:
                old = float(d.at[i, t])
                d.at[i, t] = new[(name, cyc, t)]
                audit.append({"cycle": cyc, "vehicle": name, "target": t,
                              "unit": SOURCE_ROWS[t][2], "fuel_use_per_100km": fc[(name, cyc)],
                              "old": old, "new": new[(name, cyc, t)],
                              "change_pct": 100 * (new[(name, cyc, t)] / old - 1) if old else np.nan})
        d.to_csv(OUT / f"vehicle_{cyc}.csv", index=False, float_format="%.12g")
    pd.DataFrame(audit).to_csv(OUT / "inventory_audit.csv", index=False)
    diag.to_csv(OUT / "fit_diagnostics.csv", index=False)
    (OUT / "INVENTORY_ASSUMPTIONS.txt").write_text(
        __doc__ + f"\nCHARGING_EFFICIENCY={CHARGING_EFFICIENCY}\nGRID_PRIMARY_RATIO={GRID_PRIMARY_RATIO}\n",
        encoding="utf-8")
    print("written", OUT)


if __name__ == "__main__":
    main()
