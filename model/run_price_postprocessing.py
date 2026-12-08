"""Regenerate price-dependent outputs without overwriting the earlier release."""
from pathlib import Path
import sys
import shutil
import json
import hashlib
import contextlib
import pandas as pd
from config import CYCLES

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / 'multiseed_results_lca_price_corrected'
FIGURES = ROOT / 'figures_lca_price_corrected'
SCENARIOS = ROOT / 'scenario_results_lca_price_corrected'
SUP = ROOT / 'supplementary_lca_price_corrected'

def main():
    manifest = json.loads((RESULTS / 'run_manifest.json').read_text())
    assert manifest['status'] == 'complete'
    for cycle, name in CYCLES.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == manifest['input_sha256'][cycle]
    for folder in (FIGURES, SCENARIOS, SUP):
        folder.mkdir(exist_ok=True)
    import run_corrected_policy_scenarios as scenarios
    scenarios.OUT = SCENARIOS
    scenarios.main()
    print('[done] policy scenarios', flush=True)
    import run_fiscal_gap_sensitivity_all_cycles as sensitivity
    rows, gaps = sensitivity.run_sweeps(sensitivity.load_cycles())
    rows.to_csv(SUP / 'Table_S1_cycle_sensitivity_results.csv', index=False)
    gaps.to_csv(SUP / 'Table_S2_fiscal_information_gap_sensitivity.csv', index=False)
    sensitivity.plot_gaps(gaps, SUP)
    # Driving data are unaffected by vehicle purchase prices.
    for path in (ROOT / 'supplementary_lca_corrected').glob('*.csv'):
        if path.name.startswith(('Data_', 'Table_S3')):
            shutil.copy2(path, SUP / path.name)
    print('[done] fiscal-gap sensitivity', flush=True)
    import evaluate_uniform_damage as damage
    damage.OUT = ROOT / 'emission_cost_evaluation_lca_price_corrected'
    with (SCENARIOS / 'damage_sensitivity_log.txt').open('w', encoding='utf-8') as log:
        with contextlib.redirect_stdout(log):
            damage.main()
    print('[done] damage-cost sensitivity', flush=True)
    import export_fiscal_reconciliation as reconciliation
    sys.argv = ['export_fiscal_reconciliation.py', '--results', str(RESULTS)]
    reconciliation.main()
    import plot_multiseed_publication as plots
    plots.DATA, plots.OUT = RESULTS, FIGURES
    plots.pareto_figure()
    plots.hypervolume_figure()
    plots.fiscal_gap_figure()
    import plot_sci_scenarios_lca as sci
    sci.OUT, sci.DATA_OUT = FIGURES, SCENARIOS / 'vehicle_sci_2039.csv'
    sci.main()
    print('[complete] price-dependent postprocessing', flush=True)

if __name__ == '__main__':
    main()
