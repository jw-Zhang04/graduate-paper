from pathlib import Path
import pandas as pd
import numpy as np
V=Path(__file__).resolve().parent.parent
D=Path(__file__).resolve().parent
seeds=[9101,9102,9103,9201,9202,9203]
data=[]
for lib,labels in [('MOT','down up walk run stand sit'),('WISDM','walk run stairs sit stand'),('AICOS','walk run up down sit stand')]:
    labels=labels.split()
    k=len(labels)
    for h in range(4):
        for seed in ([9101,9201] if lib=='AICOS' else seeds):
            stem=f'{lib}_{h}_{seed}'
            with np.load(V/'runs'/D.name/(stem+'.npz')) as raw,np.load(V/'runs/fixed'/(stem+'_1200_w1.npz')) as ref:
                y=raw['y']; person=raw['person']
                np.testing.assert_array_equal(y,ref['y'])
                np.testing.assert_array_equal(person,ref['person'])
                for method in ['P6','Reverse','LS10','Group','Coarse']:
                    z=(ref if method=='LS10' else raw)[method].argmax(1)
                    for p in set(person):
                        mask=person==p
                        cm=np.bincount(y[mask]*k+z[mask],minlength=k*k).reshape(k,k)
                        r=100*cm/cm.sum(1,keepdims=True)
                        f=200*cm.diagonal()/(cm.sum(0)+cm.sum(1))
                        for j,truth in enumerate(labels):
                            data.append(dict(ds=lib,model=method,truth=truth,F1=f[j],**dict(zip(labels,r[j]))))
x=pd.DataFrame(data).groupby(['ds','model','truth']).mean()
for key in ['LS10','Coarse','Reverse']:
    print('Prior6 minus',key)
    print((x.xs('P6',level='model')-x.xs(key,level='model')).round(3).to_string())
x.to_csv(D/'actions.csv',float_format='%.7f')
