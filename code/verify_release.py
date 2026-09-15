"""Read-only verification of the bundled price-corrected release."""
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
from config import CYCLES
from car_model_optimized import Car
ROOT=Path(__file__).resolve().parent.parent
RESULTS=ROOT/'multiseed_results_lca_price_corrected'
manifest=json.loads((RESULTS/'run_manifest.json').read_text())
assert manifest['status']=='complete'
for cycle,name in CYCLES.items():
    path=Path(__file__).resolve().parent/name
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['input_sha256'][cycle]
    for seed in range(1,6):
        with np.load(RESULTS/f'raw_{cycle}_seed{seed}.npz',allow_pickle=True) as archive:
            assert int(archive['seed'])==seed and len(archive['history_F'])==150
            assert np.isfinite(archive['F']).all()
sup=ROOT/'supplementary_lca_price_corrected'
for n in range(1,10):assert list(sup.glob(f'Table_S{n}_*.csv')),n
decomp=pd.read_csv(sup/'Table_S8_tce_decomposition.csv')
for cycle,name in CYCLES.items():
    for row in pd.read_csv(Path(__file__).resolve().parent/name).to_dict('records'):
        row['annual_vkt']=15000
        car=Car(**row)
        tce=car.calculate_tce(15,.06,.02,1,1,1,1)[0][-1]
        expected=decomp[(decomp.cycle==cycle)&(decomp.vehicle==car.name)].iloc[0].discounted_15yr_tce_usd_per_vehicle
        np.testing.assert_allclose(tce,expected,rtol=1e-12)
print('PASS: 20 seed archives; input hashes; S1-S9; 28 production-consistent TCE totals.')
