"""Independent checks on the key outcomes using sklearn rather than the custom class counts."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score, log_loss
P=Path(__file__).parent
a=np.load(P/'natural_targets.npz');b=np.load(P/'natural_predictions.npz')
y=a['y'].repeat(2);u=a['u'].repeat(2)
assert len(y)==990 and len(np.unique(u))==14
pr=dict(zip(b['names'],b['p']))
def measures(q):
    q=q.astype('float64');q/=q.sum(1,keepdims=True)
    f=[]
    for h in range(14):
        s=u==h
        gold=y[s];pred=q[s]
        f.append([100*f1_score(gold,pred.argmax(1),average='macro',labels=np.arange(12),zero_division=0),
                  log_loss(gold,pred,labels=np.arange(12))])
    return np.array(f)
d=pd.read_csv(P/'natural_contrasts.csv')
for row in d.itertuples():
    if row.model=='teacher':
        g=int(row.source=='wide')
        v=[np.vstack([a['p'][i,m,g,a['u']==i].reshape(-1,12) for i in range(14)]) for m in (0,1)]
    else:
        v=[pr['|'.join([row.model,row.input,row.source,m,m,str(row.T)])] for m in ['rms','center']]
    first,second=map(measures,v)
    np.testing.assert_allclose((first-second).mean(0),[row.F1_d,row.NLL_d],atol=1.e-6)
assert len(d)==18
out=pd.read_csv(P/'natural_paths.csv')
assert (out.groupby(['model','input','source','T'])['count'].sum()==990).all()
p=np.load(P/'predictions.npz')
assert np.array_equal(p['y'],y) and np.array_equal(p['u'],u)
di=dict(zip(p['names'],p['p']))
part=[di['linear|center|center|wide_'+k+'|exact'] for k in ['own','other']]
delta=measures(part[0])-measures(part[1])
f=pd.read_csv(P/'contrasts.csv').query("student=='linear' and pre=='center' and teacher=='center' and target=='wide_own' and route=='exact' and contrast=='own-other'").iloc[0]
np.testing.assert_allclose(delta.mean(0),[f.difference,f.nll_diff],atol=1.e-6)
print('Validated all 18 natural contrasts, paired source main estimate and 990 endpoint accounting.')

