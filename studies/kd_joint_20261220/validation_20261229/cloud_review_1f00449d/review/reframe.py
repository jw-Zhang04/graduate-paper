"""Analyse paired and rotation results. Argument: validation_20261229 directory."""
from pathlib import Path
import pandas as pd,numpy as np,sys
out=Path(__file__).resolve().parent
b=Path(sys.argv[1]) if len(sys.argv)>1 else None
a=pd.read_csv(b/'xai_new_20261230/natural_boundary_20261230/results/bootstrap.csv' if b else out/'near.csv')
v=a.query("scope=='near_close'").pivot(index=['contrast','dataset'],columns='metric',values='mean')*100
v['ep2']=(v.split-v.reverse)/2
v['epK']=(v.end_i+v.end_j)/2
v['diff']=v.ep2-v.epK
v['third_pair']=v.split-v.both
assert np.allclose(v.loc['axis_mass_interaction'].values,(v.loc['M6-P6']-v.loc['M3-P3']).values,atol=1e-6)
v.to_csv(out/'near_effects.csv')
print(v.loc[['M6-P6','M3-P3','M6-M3','S6-M6','axis_mass_interaction'],['split','reverse','ep2','both','epK','diff']].round(4))
c=pd.read_csv(b/'decision_loss.csv' if b else out/'curves.csv')
t=c[(c.ds!='main3')&(c.budget.astype(str).isin(['1200','2400']))&(c.scale=='raw')&c.contrast.isin(['Prior6-RotMean','Prior6-LS10','Prior6-Prior3','Prior3-LS10','LS10-RotMean'])]
v=t.pivot(index=['width','budget','ds'],columns='contrast',values='F1')
assert len(v)==12 and not v.isna().any().any()
v['assignment']=v['Prior6-RotMean']*v.index.get_level_values('ds').map({'MOT':.8,'WISDM':.75,'AICOS':.8})
v['orbit']=v['Prior6-LS10']-v['assignment']
assert np.allclose(v['Prior6-LS10'],v['Prior6-RotMean']-v['LS10-RotMean'])
v.to_csv(out/'orbit.csv')
print(v[['Prior6-Prior3','assignment','orbit']].round(4))
v.groupby(level=['width','budget']).mean().to_csv(out/'orbit_mean.csv')
print(v.groupby(level=['width','budget']).mean().round(4).to_string())
