# Feebate Sustainable Mobility

This repository provides the Python source code used for the downstream feebate-policy analysis and two author-owned Tehran driving profiles, TDC-2 and TDC-3, associated with the manuscript *A Data-Driven Framework for Sustainable Urban Mobility: Observed Local Driving Profiles, Life-Cycle Impacts, and Sensitivity-Informed Feebate Policy*.

## Public-release scope

The repository includes:

- Python code for the fleet, fiscal, TCO, sensitivity, and multi-objective optimization analyses;
- vehicle-level exported inputs for TDC-2 and TDC-3; and
- the TDC-2 and TDC-3 time-speed profiles on their archived 1-s grids and processed 5-s simulation grids.

It does **not** include WLTC, TDC-1, the complete approximately 500-trip archive, proprietary AMESim model files, original GREET projects, manuscript files, or reviewer correspondence. Accordingly, the repository supports execution for TDC-2 and TDC-3 from exported vehicle-level inputs; it does not reproduce the complete physical simulation chain from first principles.

## Folder structure

```text
code/                              Python analysis and optimization code
data/driving_cycles/source_1s/     archived TDC-2 and TDC-3 time-speed traces
data/driving_cycles/processed_5s/  processed profiles supplied to simulation
```

The driving-profile files contain elapsed time and vehicle speed only; geographic coordinates and driver identifiers are not included.

## Installation

Python 3.12 was used for the verified analysis environment.

```bash
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Verification and use

Run the fiscal-accounting unit tests:

```bash
cd code
python -m unittest test_fiscal_accounting
```

Run a short functional test for the two released cases:

```bash
python run_multiseed.py --seeds 1 --cycles TDC-2 TDC-3 --pop 40 --gen 15 --out ../quick_test_results
```

Reproduce the optimization budget reported in the manuscript for the two released profiles:

```bash
python run_multiseed.py --seeds 1 2 3 4 5 --cycles TDC-2 TDC-3 --pop 200 --gen 150 --out ../multiseed_results
```

## Data provenance

TDC-2 and TDC-3 are author-owned observed trips reused from prior work by Shojaeefard and Raeesi. They were recorded through an OBD-II-connected acquisition workflow at nominal 1-s intervals. Only elapsed time and speed are released here. The profiles correspond to previously used operating cases and are not presented as statistically representative Tehran driving cycles.

Associated source publication:

Shojaeefard, M. H., & Raeesi, M. (2024). Dynamic analysis and performance improvement of a GDI engine and fuel cell under real driving conditions using machine learning technique. *International Journal of Hydrogen Energy*. https://doi.org/10.1016/j.ijhydene.2023.10.102

## Limitations

The repository does not contain the proprietary AMESim project or a fully reconstructable GREET project. The code operates on exported vehicle-level inputs. The released TDC-2 and TDC-3 profiles are individual observed trips and must not be interpreted as a population-representative sample of Tehran driving.

## Citation

Citation metadata are provided in `CITATION.cff`. A version-specific Zenodo DOI will be added after the first GitHub release is archived.

## Licenses

The source code is provided under the MIT License in the repository-root
`LICENSE` file. The author-owned TDC-2 and TDC-3 time-speed data are provided
under the Creative Commons Attribution 4.0 International License (CC BY 4.0),
as specified in `data/LICENSE`.
