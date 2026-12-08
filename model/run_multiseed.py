"""Resumable multi-seed NSGA-II study with common-reference diagnostics."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from pymoo.indicators.hv import HV
from scipy.stats import t as student_t

from config import FrameworkConfig
from optimizer import run_cycle


def nondominated_mask(F):
    """Return minimization-space non-dominated mask."""
    keep = np.ones(len(F), dtype=bool)
    for i in range(len(F)):
        if not keep[i]:
            continue
        dominated_by_other = np.any(
            np.all(F <= F[i], axis=1) & np.any(F < F[i], axis=1)
        )
        if dominated_by_other:
            keep[i] = False
    return keep


def normalize(F, lo, span):
    return (F - lo) / span


def generational_distance(front, reference):
    distances = np.linalg.norm(front[:, None, :] - reference[None, :, :], axis=2)
    return float(np.mean(np.min(distances, axis=1)))


def deb_spread(front, reference):
    """Deb diversity metric Delta in normalized two-objective space."""
    if len(front) < 2:
        return float("nan")
    front = front[np.argsort(front[:, 0])]
    reference = reference[np.argsort(reference[:, 0])]
    consecutive = np.linalg.norm(np.diff(front, axis=0), axis=1)
    mean_d = consecutive.mean()
    d_first = np.linalg.norm(front[0] - reference[0])
    d_last = np.linalg.norm(front[-1] - reference[-1])
    denominator = d_first + d_last + len(consecutive) * mean_d
    if denominator == 0:
        return 0.0
    return float(
        (d_first + d_last + np.abs(consecutive - mean_d).sum())
        / denominator
    )


def strategic_values(F, X):
    sci, cost = -F[:, 0], F[:, 1]
    s = (sci - sci.min()) / (np.ptp(sci) + 1e-12)
    c = (cost - cost.min()) / (np.ptp(cost) + 1e-12)
    indices = {
        "Maximum_Sustainability": int(np.argmax(sci)),
        "Optimal_Compromise": int(np.argmax(s - c)),
        "Maximum_Profit": int(np.argmin(cost)),
    }
    rows = []
    for point, idx in indices.items():
        rows.append({
            "point": point, "SCI": sci[idx], "net_cost_usd": cost[idx],
            "rebate_pivot": X[idx, 0],
            "fuel_pivot": X[idx, 1], "fee_rate": X[idx, 2],
        })
    return rows


def save_run(path, result, seed):
    histories = np.empty(len(result.history_F), dtype=object)
    histories[:] = result.history_F
    np.savez_compressed(
        path, F=result.F, X=result.X, history_F=histories,
        runtime_s=result.runtime_s, seed=seed,
    )


def load_run(path):
    data = np.load(path, allow_pickle=True)
    return SimpleNamespace(
        F=np.asarray(data["F"], dtype=float),
        X=np.asarray(data["X"], dtype=float),
        history_F=[np.asarray(x, dtype=float) for x in data["history_F"]],
        runtime_s=float(data["runtime_s"]), seed=int(data["seed"]),
    )


def summarize_cycle(cycle, runs, out_dir):
    all_final = np.vstack([r.F for r in runs])
    reference_raw = all_final[nondominated_mask(all_final)]
    all_history = np.vstack([F for r in runs for F in r.history_F])
    lo, hi = all_history.min(axis=0), all_history.max(axis=0)
    span = np.where(hi > lo, hi - lo, 1.0)
    reference = normalize(reference_raw, lo, span)
    hv = HV(ref_point=np.full(all_final.shape[1], 1.05))

    metric_rows, trajectory_rows, strategic_rows = [], [], []
    for run in runs:
        front = normalize(run.F, lo, span)
        trajectory = [hv(normalize(F, lo, span)) for F in run.history_F]
        metric_rows.append({
            "cycle": cycle, "seed": run.seed, "n_pareto": len(run.F),
            "runtime_s": run.runtime_s, "HV_final": trajectory[-1],
            "HV_gain_last20pct": trajectory[-1] - trajectory[int(.8 * len(trajectory))],
            "GD": generational_distance(front, reference),
            "spread_Delta": deb_spread(front, reference),
        })
        trajectory_rows.extend({
            "cycle": cycle, "seed": run.seed, "generation": generation,
            "hypervolume": value,
        } for generation, value in enumerate(trajectory, start=1))
        for row in strategic_values(run.F, run.X):
            strategic_rows.append({"cycle": cycle, "seed": run.seed, **row})

    metrics = pd.DataFrame(metric_rows)
    trajectories = pd.DataFrame(trajectory_rows)
    strategic = pd.DataFrame(strategic_rows)

    pooled_X = np.vstack([r.X for r in runs])
    pooled_mask = nondominated_mask(all_final)
    pooled = pd.DataFrame({
        "SCI": -all_final[pooled_mask, 0],
        "net_cost_usd": all_final[pooled_mask, 1],
        "rebate_pivot": pooled_X[pooled_mask, 0],
        "fuel_pivot": pooled_X[pooled_mask, 1],
        "fee_rate": pooled_X[pooled_mask, 2],
    }).sort_values("SCI")
    pooled_strategic = pd.DataFrame([
        {"cycle": cycle, **row}
        for row in strategic_values(
            all_final[pooled_mask], pooled_X[pooled_mask]
        )
    ])

    metrics.to_csv(out_dir / f"{cycle}_seed_metrics.csv", index=False)
    trajectories.to_csv(out_dir / f"{cycle}_hv_trajectories.csv", index=False)
    strategic.to_csv(out_dir / f"{cycle}_strategic_points_by_seed.csv", index=False)
    pooled.to_csv(out_dir / f"{cycle}_pooled_pareto.csv", index=False)
    pooled_strategic.to_csv(
        out_dir / f"{cycle}_pooled_strategic_points.csv", index=False
    )
    return metrics, trajectories, strategic


def ci_summary(frame, group_cols, value_cols):
    rows = []
    for keys, group in frame.groupby(group_cols, sort=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = dict(zip(group_cols, keys))
        for col in value_cols:
            values = group[col].astype(float)
            row[f"{col}_mean"] = values.mean()
            row[f"{col}_sd"] = values.std(ddof=1)
            critical = student_t.ppf(0.975, df=len(values) - 1)
            row[f"{col}_ci95_halfwidth"] = (
                critical * values.std(ddof=1) / np.sqrt(len(values))
            )
        row["n_seeds"] = len(group)
        rows.append(row)
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--cycles", nargs="+", default=["WLTC", "TDC-1", "TDC-2", "TDC-3"])
    p.add_argument("--pop", type=int, default=200)
    p.add_argument("--gen", type=int, default=150)
    p.add_argument("--out", type=Path, default=Path("multiseed_results"))
    p.add_argument("--fee-threshold", choices=["fleet_average", "baseline_car"], default="fleet_average")
    return p.parse_args()


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = FrameworkConfig()
    cfg.opt.pop_size, cfg.opt.n_gen = args.pop, args.gen
    cfg.opt.fee_threshold_mode = args.fee_threshold
    input_sha256 = {
        cycle: hashlib.sha256(Path(cfg.cycles[cycle]).read_bytes()).hexdigest()
        for cycle in args.cycles
    }
    manifest = {
        "seeds": args.seeds, "cycles": args.cycles,
        "population": args.pop, "generations": args.gen,
        "input_sha256": input_sha256, "fee_threshold_mode": args.fee_threshold,
        "status": "running",
    }
    manifest_path = args.out / "run_manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        keys = ("seeds", "cycles", "population", "generations", "input_sha256", "fee_threshold_mode")
        mismatches = [key for key in keys if previous.get(key) != manifest[key]]
        if mismatches:
            raise RuntimeError(
                "Cannot resume because run settings or inputs changed "
                f"({', '.join(mismatches)}). Use a new --out directory."
            )
    manifest_path.write_text(json.dumps(manifest, indent=2))

    all_metrics, all_trajectories, all_strategic = [], [], []
    for cycle in args.cycles:
        cycle_runs = []
        for seed in args.seeds:
            path = args.out / f"raw_{cycle}_seed{seed}.npz"
            if path.exists():
                print(f"[resume] {cycle} seed={seed}", flush=True)
                result = load_run(path)
            else:
                print(f"[run] {cycle} seed={seed} pop={args.pop} gen={args.gen}", flush=True)
                cfg.opt.seed = seed
                vehicles = pd.read_csv(cfg.cycles[cycle])
                result = run_cycle(cycle, vehicles, cfg)
                # Keep the attribute explicit so fresh and resumed results have
                # the same interface during within-cycle aggregation.
                result.seed = seed
                save_run(path, result, seed)
                print(f"[done] {cycle} seed={seed} runtime={result.runtime_s}s", flush=True)
            cycle_runs.append(result)
        metrics, trajectories, strategic = summarize_cycle(cycle, cycle_runs, args.out)
        all_metrics.append(metrics)
        all_trajectories.append(trajectories)
        all_strategic.append(strategic)

    metrics = pd.concat(all_metrics, ignore_index=True)
    trajectories = pd.concat(all_trajectories, ignore_index=True)
    strategic = pd.concat(all_strategic, ignore_index=True)
    metrics.to_csv(args.out / "all_seed_metrics.csv", index=False)
    trajectories.to_csv(args.out / "all_hv_trajectories.csv", index=False)
    strategic.to_csv(args.out / "all_strategic_points_by_seed.csv", index=False)
    ci_summary(
        metrics, ["cycle"], ["HV_final", "HV_gain_last20pct", "GD", "spread_Delta"]
    ).to_csv(args.out / "convergence_metrics_ci95.csv", index=False)
    ci_summary(
        strategic, ["cycle", "point"], ["SCI", "net_cost_usd"]
    ).to_csv(args.out / "strategic_points_ci95.csv", index=False)

    # Paired-by-seed Fiscal Information Gap. Pairing removes common stochastic
    # variation and matches the cycle comparison reported in the manuscript.
    max_s = strategic[strategic["point"] == "Maximum_Sustainability"]
    wide = max_s.pivot(index="seed", columns="cycle", values="net_cost_usd")
    gap_rows = []
    reference = "WLTC"
    for cycle in args.cycles:
        gap = wide[cycle] - wide[reference]
        critical = student_t.ppf(0.975, df=len(gap) - 1)
        gap_rows.append({
            "cycle": cycle, "reference": reference,
            "gap_mean_usd": gap.mean(), "gap_sd_usd": gap.std(ddof=1),
            "gap_ci95_halfwidth_usd": (
                critical * gap.std(ddof=1) / np.sqrt(len(gap))
            ),
            "gap_min_usd": gap.min(), "gap_max_usd": gap.max(),
            "n_seeds": len(gap),
        })
    pd.DataFrame(gap_rows).to_csv(
        args.out / "fiscal_information_gap_ci95.csv", index=False
    )

    manifest["status"] = "complete"
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print("[complete] all requested cycles and seeds", flush=True)


if __name__ == "__main__":
    main()
