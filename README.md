# Feebate Sustainable Mobility — version 1.1.0 (manuscript revision 3)

Code, policy-model inputs and results for *A Data-Driven Framework for Sustainable Urban Mobility: Observed Local
Driving Profiles, Life-Cycle Impacts, and Sensitivity-Informed Feebate Policy* (Sustainable Cities and Society,
SCSI-D-25-13810, revision 3), together with the authors' Tehran driving profiles TDC-2 and TDC-3.

## Changes from 1.0.0
- Paired fiscal accounting: policy run minus no-feebate run under the same existing (price-gap) subsidies
  (`model/policy_model_v3.py`); SCI computed before feebate transfers; fees are real charges.
- One-off insurance (x1.03) and CO2 (x1.02) multipliers removed (`model/car_model_optimized.py`).
- Localised inventory `model/inventory_v3/` (all four cycles; charge-balanced hybrids, EV at charging inlet,
  first-generation Mirai FCHEV model).
- NSGA-II (pymoo 0.6.2; population 200, 150 generations, 5 seeds) for two fee-threshold variants:
  `results/multiseed_v3_main_final3/` (fleet-average threshold, main) and `results/multiseed_v3_rebate_only_final3/`.
- All revision-3 sensitivities (`results/rev3_*`) and the CSV files of Supplementary Tables S1–S22
  (`results/supplementary_r3/`).

## Contents
```text
model/                     Python code; inventory_v3/ holds the vehicle-level inputs of the policy model
tests/                     unit tests (30)
baseline_subsidy_rates.json existing subsidy rates s_k
data/driving_cycles/       TDC-2 and TDC-3 time-speed traces (1-s source, 5-s processed); time and speed only
results/                   final optimisation archives, sensitivities and supplementary-table CSVs
```
Not included: WLTC (UN GTR No. 15) and TDC-1 (Mafi et al., 2022) traces, proprietary AMESim models and their
result files, and the GREET workbooks (download GREET 2025 from Argonne National Laboratory to rerun
`run_rev3_greet1_inventory.py`). Figures 1–3 and Table S22 (`make_supp_s22_hybrid_soc.py`, which reads the AMESim result files) therefore cannot be
regenerated from this record alone; every policy,
fiscal and sensitivity result can.

## Use
```bash
python -m pip install -r requirements.txt        # Python 3.10-3.12
python -m unittest discover -s tests             # 30 tests
cd model
python run_rev3_table10.py                        # one-way sensitivities (Table 10, Tables S1-S2)
python make_supp_tables_r3.py                     # Tables S11-S21 (S12 is evaluated here)
python run_multiseed.py --help                    # NSGA-II runs (full runs take several hours)
```
All costs are present values to 2025 in constant 2024 USD.

## Licence
MIT (code). The TDC-2 and TDC-3 traces are released under the same terms for research use.
