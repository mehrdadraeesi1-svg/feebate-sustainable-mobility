"""Stage unchanged seeds for the price-only correction; preserve old results."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from config import CYCLES

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "multiseed_results_lca_corrected"
NEW = HERE.parent / "multiseed_results_lca_price_corrected"
ARCHIVE = HERE.parent / "reproducibility_package_lca_corrected" / "code"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    previous = json.loads((OLD / "run_manifest.json").read_text())
    assert previous["status"] == "complete"
    assert previous["cycles"] == list(CYCLES)
    assert previous["seeds"] == [1, 2, 3, 4, 5]
    assert (previous["population"], previous["generations"]) == (200, 150)
    # Compare the simulation engine against the archived LCA-corrected release.
    for name in ("config.py", "optimizer.py", "problem.py", "car_model_optimized.py",
                 "car_select.py", "fleet_simulation.py", "fiscal_accounting.py"):
        assert sha(HERE / name) == sha(ARCHIVE / name), f"Engine changed: {name}"
    hashes = {cycle: sha(HERE / name) for cycle, name in CYCLES.items()}
    baseline = pd.read_csv(HERE / CYCLES["WLTC"]).set_index("name")["price"]
    for cycle, name in CYCLES.items():
        current = pd.read_csv(HERE / name)
        pd.testing.assert_series_equal(current.set_index("name")["price"], baseline)
        if cycle != "TDC-1":
            assert hashes[cycle] == previous["input_sha256"][cycle], cycle
        else:
            archived = ARCHIVE / name
            assert sha(archived) == previous["input_sha256"][cycle]
            expected = pd.read_csv(archived)
            expected.loc[expected["name"] == "Gasoline HEV", "price"] = 20000
            expected.loc[expected["name"] == "CNG HEV", "price"] = 21000
            pd.testing.assert_frame_equal(current, expected)
    manifest = {key: previous[key] for key in
                ("seeds", "cycles", "population", "generations")}
    manifest.update(input_sha256=hashes, status="prepared")
    sources = []
    for cycle in CYCLES:
        if cycle == "TDC-1":
            continue
        for seed in previous["seeds"]:
            path = OLD / f"raw_{cycle}_seed{seed}.npz"
            with np.load(path, allow_pickle=True) as data:
                assert int(data["seed"]) == seed
                assert len(data["history_F"]) == previous["generations"]
                assert np.isfinite(data["F"]).all()
            sources.append(path)
    # Refuse to overwrite any existing run directory.
    NEW.mkdir(exist_ok=False)
    for path in sources:
        shutil.copy2(path, NEW / path.name)
        assert sha(path) == sha(NEW / path.name)
    (NEW / "run_manifest.json").write_text(json.dumps(manifest, indent=2))
    provenance = {
        "source_directory": str(OLD),
        "changed_prices_TDC-1": {"Gasoline HEV": [28000, 20000], "CNG HEV": [29000, 21000]},
        "reused_raw_sha256": {path.name: sha(path) for path in sources},
        "pending_cycles": ["TDC-1"],
        "note": "Only input prices changed. Archived code comparison passed; old results preserved."
    }
    (NEW / "price_correction_provenance.json").write_text(json.dumps(provenance, indent=2))
    inputs = NEW / "input_snapshot"
    inputs.mkdir()
    for name in CYCLES.values():
        shutil.copy2(HERE / name, inputs / name)
    print(f"Prepared {NEW}: 15 unchanged seeds reused; 5 TDC-1 seeds pending.")


if __name__ == "__main__":
    main()
