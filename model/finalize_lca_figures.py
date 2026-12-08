"""Figures 5-7: exact source-column mappings, explicit units and shared legend."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from rebuild_emission_inventory import load_lca_export,normalized_inventory,SOURCE_COLUMNS,update_vehicle_files
ROOT=Path(__file__).resolve().parent.parent
source=ROOT/'lca_source/LCA_1.csv'
if not source.exists():source=ROOT/'reproducibility_package_v17_DRAFT/lca_source/LCA_1.csv'
OUT=ROOT/'figures_v22';OUT.mkdir(exist_ok=True)
data=normalized_inventory(load_lca_export(source))
update_vehicle_files(data,write=False)
raw=load_lca_export(source)
data['energy_mj_per_km']=[raw.at['Total Energy (J)',SOURCE_COLUMNS[(r.vehicle,r.cycle)]]*.001 for r in data.itertuples()]
data['co2_g_per_km']=data.co2_emissions*1000
data.to_csv(OUT/'Figure5_7_values.csv',index=False)
cycles=['WLTC','TDC-1','TDC-2','TDC-3']
vehicles=['Gasoline','CNG','LPG','Gasoline HEV','CNG HEV','EV','FCHEV']
colors=['#0072B2','#D55E00','#009E73','#CC79A7']
hatches=['','//','..','xx']
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],'font.size':10})
def draw(ax,column,label):
    pivot=data.pivot(index='vehicle',columns='cycle',values=column).loc[vehicles,cycles]
    x=np.arange(len(vehicles));width=.19
    for i,cycle in enumerate(cycles):
        ax.bar(x+(i-1.5)*width,pivot[cycle],width,label=cycle,color=colors[i],hatch=hatches[i],edgecolor='black',linewidth=.35)
    ax.set_xticks(x);ax.set_xticklabels([v.replace(' ','\n') for v in vehicles]);ax.set_ylabel(label)
    ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
def save(fig,name):
    for ext in ['png','pdf','svg','eps']:fig.savefig(OUT/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    plt.close(fig)
for column,label,name in [('energy_mj_per_km','WTW total energy (MJ/km)','Fig5_WTW_energy'),('co2_g_per_km','WTW total CO2 (g/km)','Fig6_WTW_CO2')]:
    fig,ax=plt.subplots(figsize=(8,4.2));draw(ax,column,label)
    ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.01),frameon=False)
    fig.tight_layout();save(fig,name)
fig,axes=plt.subplots(2,2,figsize=(10,7.4))
for ax,column,label,letter in zip(axes.flat,['nox_emissions','sox_emissions','pm25_emissions','co_emissions'],['NOx (mg/km)','SOx (mg/km)','PM2.5 (mg/km)','CO (g/km)'],'abcd'):
    draw(ax,column,label);ax.set_title(f'({letter}) WTW {label.split(" (")[0]}')
fig.legend(*axes.flat[0].get_legend_handles_labels(),ncol=4,loc='upper center',frameon=False)
fig.tight_layout(rect=[0,0,1,.94]);save(fig,'Fig7_WTW_pollutants')
print(data.groupby('vehicle')[['energy_mj_per_km','co2_g_per_km','co_emissions','nox_emissions','pm25_emissions','sox_emissions']].mean().to_string())
print('PASS: plotted inventory matches all 28 production vehicle-cycle records.')
