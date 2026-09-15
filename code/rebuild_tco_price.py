"""Reproduce Fig.4 and Tables 3-4 using the production TCO implementation."""
from pathlib import Path
import sys
import inspect
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from car_model_optimized import Car
from config import CYCLES
from fleet_simulation import simulate_fleet_evolution_with_dual_feebate

ROOT=Path(__file__).resolve().parent.parent
parser=argparse.ArgumentParser()
parser.add_argument('--out',type=Path,default=ROOT/'tco_price_corrected')
OUT=parser.parse_args().out.resolve()
OUT.mkdir(exist_ok=True)
VKT=inspect.signature(simulate_fleet_evolution_with_dual_feebate).parameters['annual_vkt'].default
names={'ICE':'Gasoline','ICE_CNG':'CNG','HEV':'Gasoline HEV','HEV_CNG':'CNG HEV','EV':'EV','FCHEV':'FCHEV','LPG':'LPG'}
colors=['#777777','#0072B2','#E69F00','#009E73','#56B4E9','#D55E00','#CC79A7']
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10})
fig,axes=plt.subplots(2,2,figsize=(10,7.2),sharex=True,sharey=True)
totals=[]; annual=[]; traces=[]
for ax,(cycle,filename) in zip(axes.flat,CYCLES.items()):
    for color,row in zip(colors,pd.read_csv(Path(__file__).parent/filename).to_dict('records')):
        row.update(annual_vkt=VKT,initial_subsidy=0,fuel_subsidy=0)
        car=Car(**row)
        trajectory=car.calculate_tco(15,.03,.06)
        distance=0; sums=dict(fuel=0.,maintenance=0.,insurance=0.,battery=0.)
        for j in range(15):
            distance+=VKT
            components={'fuel':car.fuel_price*car.initial_fuel_consumption*(1+car.fuel_increase_rate[min(j,len(car.fuel_increase_rate)-1)])*VKT/100,
                        'maintenance':car.maintenance_cost_per_km*(1+car.repair_percentage)*VKT,
                        'insurance':car.insurance_cost*1.03,
                        'battery':car.predict_battery_cost(2024+j)*car.battery_capacity if car.fuel_type=='Electricity' and distance>=car.displacment_battery_replace else 0.}
            discounted={k:v/(1.06**j) for k,v in components.items()}
            np.testing.assert_allclose(sum(discounted.values()),trajectory[j+1]-trajectory[j],rtol=1e-10)
            annual.append(dict(cycle=cycle,vehicle=car.name,operating_year=j+1,discount_exponent=j,**discounted))
            for k,v in discounted.items():sums[k]+=v
            if distance>=car.displacment_battery_replace:distance=0
        np.testing.assert_allclose(car.price+sum(sums.values()),trajectory[-1],rtol=1e-12)
        totals.append(dict(cycle=cycle,vehicle=car.name,purchase=car.price,**sums,total=trajectory[-1]))
        traces.extend(dict(cycle=cycle,vehicle=car.name,year=i,tco_usd=x) for i,x in enumerate(trajectory))
        ax.plot(range(16),np.array(trajectory)/1000,color=color,label=names[car.model],lw=1.5)
    ax.set_title(cycle); ax.set_xlabel('Ownership year'); ax.set_ylabel('Cumulative TCO (thousand USD)'); ax.grid(alpha=.25)
    ax.tick_params(axis='x',labelbottom=True)
fig.legend(*axes.flat[0].get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False)
fig.tight_layout(rect=[0,0,1,.90])
for ext in ['png','pdf','svg','eps']:fig.savefig(OUT/f'Fig4_TCO_price_corrected.{ext}',dpi=300,bbox_inches='tight')
data=pd.DataFrame(totals); data.to_csv(OUT/'tco_components.csv',index=False)
pd.DataFrame(annual).to_csv(OUT/'tco_annual_discounted_components.csv',index=False)
pd.DataFrame(traces).to_csv(OUT/'tco_trajectories.csv',index=False)
wide=data.pivot(index='vehicle',columns='cycle',values='total')
((wide/wide.loc['Gasoline']-1)*100).to_csv(OUT/'Table3_relative_to_gasoline.csv')
((wide.div(wide.WLTC,axis=0)-1)*100).drop(columns='WLTC').to_csv(OUT/'Table4_relative_to_WLTC.csv')
print(wide.to_string()); print('Verified 420 annual flows and 28 TCO totals; annual VKT:',VKT)
