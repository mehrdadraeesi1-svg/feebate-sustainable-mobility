"""R3 Figure 1: time shares of driving modes on the 1-s traces actually simulated (Table 2)."""
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent; OUT = HERE.parent / "figures_v3"
RC = HERE.parents[2] / "Result_cycle" / "cycle"; R2 = HERE.parents[1] / "rev" / "Fig3_energy_by_state" / "data"
def load_data(f):
    rows = []
    for l in open(f, encoding="latin1"):
        s = l.split()
        try: rows.append([float(s[0]), float(s[1])])
        except Exception: pass
    return np.array(rows)
def wltc():
    v = pd.read_csv(R2 / "wltc_cycle_vel_time.csv", skiprows=4, header=None, on_bad_lines="skip").dropna().drop_duplicates(0)
    return v[0].values, v[1].values
TR = {"WLTC": wltc(), "TDC-1": tuple(load_data(RC / "Tehran_shahab.data").T), "TDC-2": tuple(load_data(RC / "sina725_vel_vs_time.data").T),
      "TDC-3": tuple(load_data(RC / "tehran1_vel_vs_time.data").T), "TDC-3 (gap removed)": tuple(load_data(RC / "tehran1_nogap_vel_vs_time.data").T)}
COL = {"Idle": "#999999", "Cruise": "#0072B2", "Acceleration": "#009E73", "Deceleration": "#D55E00"}
rows = []
for c, (t, v) in TR.items():
    g = np.arange(0, np.floor(t[-1]) + 1); v = np.interp(g, t, v); a = np.gradient(v, g); kmh = v * 3.6
    st = np.where(kmh < 1, "Idle", np.where(a > 0.1, "Acceleration", np.where(a < -0.1, "Deceleration", "Cruise")))
    d = np.sum(np.diff(g) * (v[:-1] + v[1:]) / 2) / 1000
    rows.append(dict(cycle=c, duration_s=g[-1], distance_km=d, vmax_kmh=kmh.max(), vavg_kmh=d / g[-1] * 3600,
                     **{s: 100 * np.mean(st == s) for s in COL}))
df = pd.DataFrame(rows); df.round(2).to_csv(OUT / "Table2_Fig1_kinematics_1s.csv", index=False); print(df.round(2).to_string(index=False))
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})
fig, ax = plt.subplots(figsize=(8, 3.8)); x = np.arange(len(df)); b = np.zeros(len(df))
for s, c in COL.items():
    ax.bar(x, df[s], bottom=b, color=c, edgecolor="white", width=.6, label=s)
    for xi, v, bi in zip(x, df[s], b): ax.text(xi, bi + v / 2, f"{v:.1f}", ha="center", va="center", color="white", fontsize=8)
    b += df[s].values
ax.set_xticks(x); ax.set_xticklabels(df.cycle); ax.set_ylabel("Share of cycle time (%)"); ax.set_ylim(0, 100)
ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.0), frameon=False)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ("png", "pdf", "svg", "eps"): fig.savefig(OUT / f"Fig1_time_shares.{ext}", dpi=300, bbox_inches="tight")
