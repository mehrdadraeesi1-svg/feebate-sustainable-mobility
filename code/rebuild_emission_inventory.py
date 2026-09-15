"""Rebuild cycle-specific vehicle emissions from the per-metre LCA export."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
PACKAGED_SOURCE = HERE.parent / "lca_source" / "LCA_1.csv"
WORKSPACE_SOURCE = HERE.parents[2] / "Result_cycle" / "LCA_1.csv"
DEFAULT_SOURCE = PACKAGED_SOURCE if PACKAGED_SOURCE.exists() else WORKSPACE_SOURCE
CYCLE_FILES = {
    "TDC-1": "vehicle_TDC-1 -sci.csv",
    "TDC-2": "vehicle_TDC-2 -sci.csv",
    "TDC-3": "vehicle_TDC-3 - sci.csv",
    "WLTC": "vehicle_WLTC - sci.csv",
}

# Exact labels preserve an auditable link to the original LCA export.
SOURCE_COLUMNS = {
    ("CNG", "TDC-1"): "Car: SI Polic Senario CNG TDC-1",
    ("CNG", "TDC-2"): "Car: SI Polic Senario CNG TDC-2",
    ("CNG", "TDC-3"): "Car: SI Polic Senario CNG TDC-3",
    ("CNG", "WLTC"): "Car: SI Polic Senario CNG WLTC",
    ("CNG HEV", "TDC-1"): "Car: SI Polic Senario HEV CNG TDC-1",
    ("CNG HEV", "TDC-2"): "Car: SI Polic Senario HEV CNG TDC-2",
    ("CNG HEV", "TDC-3"): "Car: SI Polic Senario HEV CNG TDC-3",
    ("CNG HEV", "WLTC"): "Car: SI Polic Senario HEV CNG WLTC",
    ("EV", "TDC-1"): "Policy EV TDC-1",
    ("EV", "TDC-2"): "Policy EV TDC-2",
    ("EV", "TDC-3"): "Policy EV TDC-3",
    ("EV", "WLTC"): "Policy EV WLTC",
    ("LPG", "TDC-1"): "Car: SI Polic Senario LPG TDC-1",
    ("LPG", "TDC-2"): "Car: SI Polic Senario LPG TDC-2",
    ("LPG", "TDC-3"): "Car: SI Polic Senario LPG TDC-3",
    ("LPG", "WLTC"): "Car: SI Polic Senario LPG WLTC",
    ("Gasoline", "TDC-1"): "Car: SI Polic Senario Gasoline TDC1",
    ("Gasoline", "TDC-2"): "Car: SI Polic Senario Gasoline TDC2",
    ("Gasoline", "TDC-3"): "Car: SI Polic Senario Gasoline TDC3",
    ("Gasoline", "WLTC"): "Car: SI Polic Senario Gasoline WLTC",
    ("Gasoline HEV", "TDC-1"): "Car: SI Polic Senario HEV Gasoline TDC1",
    ("Gasoline HEV", "TDC-2"): "Car: SI Polic Senario HEV Gasoline TDC2",
    ("Gasoline HEV", "TDC-3"): "Car: SI Polic Senario HEV Gasoline TDC3",
    ("Gasoline HEV", "WLTC"): "Car: SI Polic Senario HEV Gasoline WLTC",
    ("FCHEV", "TDC-1"): "Policy FCHEV TDC-1",
    ("FCHEV", "TDC-2"): "Policy FCHEV TDC-2",
    ("FCHEV", "TDC-3"): "Policy FCHEV TDC-3",
    ("FCHEV", "WLTC"): "Policy FCHEV WLTC",
}

# Source values are per metre. Model units are documented beside each factor.
SOURCE_ROWS = {
    "co2_emissions": ("Total CO2 (kg)", 1_000.0, "kg/km"),
    "co_emissions": ("CO (kg)", 1_000_000.0, "g/km"),
    "nox_emissions": ("NOx (kg)", 1_000_000_000.0, "mg/km"),
    "pm25_emissions": ("PM2.5 (kg)", 1_000_000_000.0, "mg/km"),
    "sox_emissions": ("SOx (kg)", 1_000_000_000.0, "mg/km"),
}


def load_lca_export(path: Path) -> pd.DataFrame:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.reader(handle))
    return pd.DataFrame(rows[1:], columns=rows[0]).set_index("Items").apply(
        pd.to_numeric, errors="coerce"
    )


def normalized_inventory(source: pd.DataFrame) -> pd.DataFrame:
    records = []
    for (vehicle, cycle), source_column in SOURCE_COLUMNS.items():
        record = {"cycle": cycle, "vehicle": vehicle,
                  "source_column": source_column}
        for target, (source_row, multiplier, unit) in SOURCE_ROWS.items():
            value = source.at[source_row, source_column] * multiplier
            if pd.isna(value):
                raise ValueError(f"Missing {source_row!r} for {source_column!r}")
            record[target] = float(value)
            record[f"{target}_unit"] = unit
        records.append(record)
    return pd.DataFrame(records).sort_values(["cycle", "vehicle"])


def update_vehicle_files(inventory: pd.DataFrame, write: bool = True) -> None:
    for cycle, filename in CYCLE_FILES.items():
        path = HERE / filename
        vehicles = pd.read_csv(path)
        values = inventory[inventory["cycle"] == cycle].set_index("vehicle")
        missing = sorted(set(vehicles["name"]) - set(values.index))
        if missing:
            raise ValueError(f"No LCA mapping for {cycle}: {missing}")
        for target in SOURCE_ROWS:
            expected = vehicles["name"].map(values[target])
            if not write and not (vehicles[target] - expected).abs().lt(1e-10).all():
                raise ValueError(f"{path.name}: {target} does not match the LCA source")
            vehicles[target] = expected
        if write:
            vehicles.to_csv(path, index=False, float_format="%.12g")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument(
        "--audit-output", type=Path,
        default=HERE / "emission_inventory_cycle_specific.csv",
    )
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    inventory = normalized_inventory(load_lca_export(args.source))
    update_vehicle_files(inventory, write=not (args.check_only or args.audit_only))
    if args.check_only:
        print(f"Validated {len(inventory)} vehicle-cycle records from {args.source}")
    elif args.audit_only:
        inventory.to_csv(args.audit_output, index=False, float_format="%.12g")
        print(f"Wrote normalized inventory to {args.audit_output}")
    else:
        inventory.to_csv(args.audit_output, index=False, float_format="%.12g")
        print(f"Updated {len(CYCLE_FILES)} vehicle files from {args.source}")
        print(f"Wrote normalized inventory to {args.audit_output}")


if __name__ == "__main__":
    main()
