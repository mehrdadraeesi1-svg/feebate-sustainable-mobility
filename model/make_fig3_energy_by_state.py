"""R3 Figure 3: share of net energy input by driving state (Idle/Cruise/Acceleration/Deceleration).

Corrections relative to R2:
  * cycle labels: TDC-1 = Shahab, TDC-2 = Sina-725, TDC-3 = Tehran-1 (as in Table 2);
    the R2 Fig. 3 script had TDC-1/2/3 mapped to Tehran-1/Shahab/Sina-725.
  * hybrids from the recalibrated t3 Sonata models (gasoline and CNG); R2 used the
    t2 model and its 'WLTC' hybrid series was in fact the Shahab run.
  * EV TDC-3 from the rerun with the road-grade fix; FCHEV from the Argonne-based Mirai 2017 model.
Energy definition: fuel LHV energy + battery terminal energy (discharge positive), so
regenerative recovery appears as a negative Deceleration share. Conventional vehicles and the
EV on WLTC/TDC-1/TDC-2 use the R2 AMESim exports (gasoline-gallon-equivalent signals).
"""
import struct, re
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
SCS = HERE.parents[1]
RC = SCS.parent / "Result_cycle"
R2DATA = SCS / "rev" / "Fig3_energy_by_state" / "data"
OUT = HERE.parent / "figures_v3"; OUT.mkdir(exist_ok=True)

STATES = ["Idle", "Cruise", "Acceleration", "Deceleration"]
COL = {"Idle": "#999999", "Cruise": "#0072B2", "Acceleration": "#009E73", "Deceleration": "#D55E00"}
HATCH = {"Idle": "...", "Cruise": "", "Acceleration": "//", "Deceleration": "xx"}
TECH = ["CNG", "Gasoline", "LPG", "CNG HEV", "Gasoline HEV", "EV", "FCHEV"]
CYC = ["WLTC", "TDC-1", "TDC-2", "TDC-3"]
R2 = {"WLTC": ("wltc_cycle_vel_time.csv", "fuel_consuption_wltc"),
      "TDC-1": ("shahab_cycle_vel_time.csv", "fuel_consuption_Tehran_shahab"),
      "TDC-2": ("tehran_sin725_cycle_vel_time.csv", "fuel_consuption_tehran_sin725"),
      "TDC-3": ("tehran1_cycle_vel_time.csv", "fuel_consuption_tehran1")}
R2COL = {"CNG": ("", 1), "Gasoline": ("", 2), "LPG": ("", 3), "EV": ("_ev", 1), "FCHEV": ("_fchev", 1)}
LHV = {"Gasoline HEV": 43.4e6, "CNG HEV": 47.1e6}  # J/kg
HEV_EXP = {"Gasoline HEV": {"WLTC": "PHEV/t3_sonata_.WLTC.exp", "TDC-1": "PHEV/t3_sonata_.TDC1_shahab.exp",
                            "TDC-2": "PHEV/t3_sonata_.TDC2_sina.exp", "TDC-3": "PHEV/t3_sonata_.TDC3_tehran1.exp"},
           "CNG HEV": {"WLTC": "PHEV/t3_sonata_cng_.WLTC.exp", "TDC-1": "PHEV/t3_sonata_cng_.TDC_1.exp",
                       "TDC-2": "PHEV/t3_sonata_cng_.TDC_2.exp", "TDC-3": "PHEV/t3_sonata_cng_.TDC_3.exp"}}
EV_EXP = {"TDC-3": "EV/ElectricVehicle_FWD_.TDC3.exp"}
FC_EXP = {c: f"FCV/FuelCellSystemIntegration_miri_2017_.{e}.exp" for c, e in
          {"WLTC": "WLTC", "TDC-1": "TDC_1", "TDC-2": "TDC_2", "TDC-3": "TDC_3"}.items()}
LHV_H2 = 120.0e6  # J/kg


def from_fc(path):
    """Mirai 2017 model: hydrogen LHV energy + buffer-battery terminal energy (discharge positive)."""
    t, col = read_results(RC / path)
    v = col(r"v5@vehicle_2"); h = col(r"conso@FC") / 1000.0
    P = col(r"U@BatPackGene_2") * col(r"Data_Path=I@BatPackGene_2")
    soc = col(r"soc@BatPackGene_2"); dt = np.diff(t, prepend=t[0])
    if np.sign((P * dt).sum()) == np.sign(soc[-1] - soc[0]):   # make discharge positive
        P = -P
    return shares(t, v, P * dt + np.diff(h, prepend=h[0]) * LHV_H2)


def read_results(exp):
    """Load only the two files required from the current AMESim experiment."""
    if (exp / "exp.results").is_file() and (exp / "exp.var").is_file():
        b = (exp / "exp.results").read_bytes()
        metadata = (exp / "exp.var").read_bytes()
    else:
        import tarfile

        model = exp.parent / f"{exp.name.split('_.')[0]}.ame"
        with tarfile.open(model) as archive:
            b = archive.extractfile(f"{exp.name}/exp.results").read()
            metadata = archive.extractfile(f"{exp.name}/exp.var").read()
    nrec, nv = struct.unpack("<2i", b[:8]); n = -nv
    idx = struct.unpack(f"<{n}i", b[8:8 + 4 * n])
    names = metadata.decode("latin1").splitlines()
    nm = [names[i] for i in idx]; off = 8 + 4 * n; m = (len(b) - off) // 8 // (n + 1)
    d = np.frombuffer(b[off:off + m * (n + 1) * 8], dtype="<f8").reshape(m, n + 1)
    d = d[np.r_[True, np.diff(d[:, 0]) > 0]]
    def col(p):
        for i, x in enumerate(nm):
            if re.search(p, x): return d[:, i + 1]
        raise KeyError(p)
    return d[:, 0], col


def shares(t, v, dE):
    """Bin energy increments by state on a common 1-s grid (sampling-independent)."""
    t = np.asarray(t, float); ok = np.r_[True, np.diff(t) > 0]
    t, v, E = t[ok], np.asarray(v)[ok], np.cumsum(dE)[ok]
    g = np.arange(np.ceil(t[0]), np.floor(t[-1]) + 1, 1.0)
    v = np.interp(g, t, v); E = np.interp(g, t, E); dE = np.diff(E, prepend=E[0]); t = g
    a = np.gradient(v, t); kmh = v * 3.6
    st = np.where(kmh < 1, "Idle", np.where(a > 0.1, "Acceleration", np.where(a < -0.1, "Deceleration", "Cruise")))
    tot = dE.sum()
    return {s: dE[st == s].sum() / tot * 100 for s in STATES}


def from_r2(cycle, tech):
    vf, base = R2[cycle]; suf, c = R2COL[tech]
    vel = pd.read_csv(R2DATA / vf, skiprows=4, header=None, on_bad_lines="skip").dropna().drop_duplicates(0)
    d = pd.read_csv(R2DATA / f"{base}{suf}.csv", skiprows=4, header=None, on_bad_lines="skip").dropna()
    t = d[0].values; e = d[c].values
    return shares(t, np.interp(t, vel[0], vel[1]), np.diff(e, prepend=e[0]))


def from_exp(path, tech):
    t, col = read_results(RC / path)
    v = col(r"v5@vehicle")
    P_bat = -col(r"duplicate of current at port 3") * col(r"Vplus@battery")   # discharge positive
    dt = np.diff(t, prepend=t[0])
    dE = P_bat * dt
    if tech in LHV:
        f = col(r"total fuel consumption \[g\]") / 1000.0
        dE = dE + np.diff(f, prepend=f[0]) * LHV[tech]
    return shares(t, v, dE)


def main(validate=True):
    rows = []
    for c in CYC:
        for tech in TECH:
            if tech in HEV_EXP: s, src = from_exp(HEV_EXP[tech][c], tech), "t3 rerun"
            elif tech == "EV" and c in EV_EXP: s, src = from_exp(EV_EXP[c], tech), "R3 grade-fixed rerun"
            elif tech == "FCHEV": s, src = from_fc(FC_EXP[c]), "Mirai 2017 model (R3)"
            else: s, src = from_r2(c, tech), "R2 export"
            rows.append(dict(cycle=c, tech=tech, source=src, **s))
    df = pd.DataFrame(rows); df.round(2).to_csv(OUT / "Fig3_energy_by_state_values.csv", index=False)
    if validate:   # same method on the EV Shahab (TDC-1) result file vs the R2 export
        chk = from_exp("EV/ElectricVehicle_FWD_.shahab.exp", "EV")
        print("validation EV TDC-1  results-file:", {k: round(x, 1) for k, x in chk.items()},
              " R2-export:", {k: round(x, 1) for k, x in from_r2("TDC-1", "EV").items()})

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                         "axes.labelsize": 12, "axes.titlesize": 13, "xtick.labelsize": 10, "ytick.labelsize": 10})
    fig, axs = plt.subplots(2, 2, figsize=(13, 9.5), sharey=True)
    lo = min(-10, df[STATES].clip(upper=0).sum(axis=1).min() - 8)
    hi = max(110, df[STATES].clip(lower=0).sum(axis=1).max() + 8)
    for ax, c, lab in zip(axs.flat, CYC, "abcd"):
        d = df[df.cycle == c].set_index("tech").reindex(TECH)
        x = np.arange(len(TECH)); pb = np.zeros(len(TECH)); nb = np.zeros(len(TECH))
        for s in STATES:
            v = d[s].values; bot = np.where(v >= 0, pb, nb)
            ax.bar(x, v, bottom=bot, color=COL[s], hatch=HATCH[s], edgecolor="white", linewidth=0.6, width=0.7, zorder=3)
            for xi, vi, bi in zip(x, v, bot):
                if abs(vi) >= 6: ax.text(xi, bi + vi / 2, f"{vi:.0f}", ha="center", va="center", fontsize=7.5, color="white", zorder=4)
            pb += np.where(v >= 0, v, 0); nb += np.where(v < 0, v, 0)
        ax.axhline(0, color="black", lw=0.9, zorder=4)
        ax.set_title(f"({lab}) {c}"); ax.set_xticks(x); ax.set_xticklabels(TECH, rotation=25, ha="right")
        ax.set_ylim(lo, hi); ax.grid(axis="y", ls="--", alpha=0.5, zorder=0)
        for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for ax in axs[:, 0]: ax.set_ylabel("Share of net energy input (%)")
    fig.legend(handles=[Patch(facecolor=COL[s], hatch=HATCH[s], edgecolor="white", label=s) for s in STATES],
               loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.01), frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    for ext in ("png", "eps", "svg", "pdf"):
        fig.savefig(OUT / f"Fig3_energy_by_state.{ext}", dpi=300, bbox_inches="tight")
    print(df.round(1).to_string(index=False))


if __name__ == "__main__":
    main()
