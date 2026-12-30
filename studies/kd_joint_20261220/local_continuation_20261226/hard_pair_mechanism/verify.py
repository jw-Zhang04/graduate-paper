"""Independent sklearn recomputation of original deployment table; two-way descriptive bootstrap."""
import audit as a
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
def bootstrap(g):
    pt=g.pivot(index='person',columns='seed',values='delta').sort_index(); x=pt.to_numpy();assert np.isfinite(x).all()
    rng=np.random.default_rng(20261226); ii=rng.integers(x.shape[0],size=(20000,x.shape[0]));jj=rng.integers(x.shape[1],size=(20000,x.shape[1])); val=x[ii[:,:,None],jj[:,None,:]].mean((1,2));lo,hi=np.quantile(val,[.025,.975])
    return dict(mean=x.mean(),lo=lo,hi=hi,positive_people=(x.mean(1)>0).sum(),positive_seeds=(x.mean(0)>0).sum(),nperson=x.shape[0],nseed=x.shape[1])
def main():
    scores=pd.read_csv(a.OUT/'people_seed.csv').set_index(['ds','fold','seed','person','method']); arr=[]
    with np.load(a.OUT/'predictions.npz',allow_pickle=False) as z:
        for ds in ('MOT','UCI'):
            seen=set()
            for h in range(4):
                key=f'{ds}_{h}_'; y,p,row=[z[key+k] for k in ('y','person','row')];assert not seen.intersection(p);seen.update(p)
                for m in a.METHODS:
                    yp=z[key+m]
                    for si,seed in enumerate(a.SEEDS):
                        for who in np.unique(p):
                            i=(p==who);f=100*f1_score(y[i],yp[si,i],labels=np.arange(6),average=None,zero_division=0)
                            arr.append(dict(ds=ds,fold=h,seed=seed,person=who,method=m,f1=f.mean(),hard=f[:3].mean()))
            assert len(seen)==(17 if ds=='UCI' else 24)
    m=pd.DataFrame(arr).set_index(scores.index.names);assert len(m)==1476 and m.index.is_unique
    np.testing.assert_allclose(m[['f1','hard']],scores.loc[m.index,['f1','hard']],atol=1e-11)
    out=[];spec=[('primary_matched',scores.reset_index())]
    if (a.OUT/'nested_people.csv').exists():spec.extend((k,g) for k,g in pd.read_csv(a.OUT/'nested_people.csv').groupby('family'))
    for family,dd in spec:
        for ds,ss in dd.groupby('ds'):
            for key in ('hard','f1','walk_stair','stair_walk'):
                wide=ss.pivot(index=['person','seed'],columns='method',values=key);ref=wide['LS10']
                for method in sorted(set(wide.columns)-{'LS10'}):
                    g=(wide[method]-ref).rename('delta').reset_index();out.append(dict(family=family,ds=ds,metric=key,method=method,**bootstrap(g)))
    out=pd.DataFrame(out); out.to_csv(a.OUT/'joint_person_seed.csv',index=False)
    print('1476 independently scored records correct. Max gap',np.max(abs(m[['f1','hard']].to_numpy()-scores.loc[m.index,['f1','hard']].to_numpy())))
    print(out.query("metric=='hard' and method in ['plus_arrow','cal_arrow']").round(3))
if __name__=='__main__':main()
