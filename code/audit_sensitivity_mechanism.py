"""Read-only endpoint decomposition of fixed-policy sensitivity, no optimization."""
from pathlib import Path
import pandas as pd
import numpy as np
from fleet_simulation import simulate_fleet_evolution_with_dual_feebate
from sensitivity import DEFAULT_POLICY
R=Path(__file__).resolve().parent.parent
O=R/'audit_v25';O.mkdir(exist_ok=True)
data=pd.read_csv(Path(__file__).parent/'vehicle_TDC-2 -sci.csv')
grid=pd.read_csv(R/'sensitivity_results_corrected/grid_sensitivity_corrected.csv')
cases={}
for cost in [10,50]:
    d=data.copy();d['co2_cost']=cost/1000;cases[f'SCC_{cost}']=d
for target in [.081,.5]:
    r=grid.iloc[(grid.renewable_share-target).abs().argmin()]
    d=data.copy();mask=d.fuel_type=='Electricity'
    for col,rat in [('co2_emissions',r.co2_ratio),('nox_emissions',r.co2_ratio),('co_emissions',r.co2_ratio),('pm25_emissions',r.pm25_ratio),('sox_emissions',r.sox_ratio)]:d.loc[mask,col]*=rat
    cases[f'GRID_{target}']=d
rows=[];ends={}
for name,d in cases.items():
    _,f,*_=simulate_fleet_evolution_with_dual_feebate(d,**DEFAULT_POLICY)
    f=f[f.year==2039].set_index('model').sort_index();f['weight']=f.vehicles/f.vehicles.sum();ends[name]=f
    rows.extend(dict(case=name,model=m,SCI=r.SCI,weight=r.weight,weighted_SCI=r.SCI*r.weight) for m,r in f.iterrows())
pd.DataFrame(rows).to_csv(O/'sensitivity_endpoints.csv',index=False)
summary=[]
for a,b in [('SCC_10','SCC_50'),('GRID_0.081','GRID_0.5')]:
    l,h=ends[a],ends[b]
    within=float((l.weight*(h.SCI-l.SCI)).sum());mix=float(((h.weight-l.weight)*h.SCI).sum())
    delta=float((h.weight*h.SCI).sum()-(l.weight*l.SCI).sum())
    assert np.isclose(delta,within+mix)
    summary.append(dict(low=a,high=b,low_SCI=float((l.weight*l.SCI).sum()),high_SCI=float((h.weight*h.SCI).sum()),within_at_low_weights=within,composition_at_high_SCI=mix,total_change=delta))
pd.DataFrame(summary).to_csv(O/'sensitivity_decomposition.csv',index=False)
print(pd.DataFrame(summary).to_string(index=False))
