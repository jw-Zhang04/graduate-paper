"""New post hoc analysis. Run from graduate-paper root, with previous experiment unzipped to HAR_PRIOR."""
from pathlib import Path
import sys,os,numpy as np, pandas as pd
from scipy.spatial.distance import cdist
here=Path(__file__).resolve().parent
root=Path(os.environ.get('HAR_PRIOR','source')).resolve()
sys.path.insert(0,str(root/'code'))
from inputs_edge import dataset
cases={'MOT':['down','up','walk','run','stand','sit'],'UCI':['walk','up','down','sit','stand','lay']}
def greedy(d,x):
    # RMS distance in all standardized time coordinates. Each action pair has independent matching.
    x=x.astype(float).reshape(len(x),-1)
    x/=np.sqrt(np.mean(x*x,axis=1,keepdims=True))
    rows=[]
    for s,g in d.groupby('person'):
        for a,b in [('walk','down'),('walk','up'),('sit','stand')]:
            i,j=map(types.index,[a,b])
            u=g.index[g.y==i].to_numpy();v=g.index[g.y==j].to_numpy()
            ds=cdist(x[u],x[v])/np.sqrt(x.shape[1])
            used=set()
            for k in np.argsort(ds.ravel(),kind='stable'):
                l,r=divmod(k,len(v))
                if u[l] in used or v[r] in used: continue
                used.update([u[l],v[r]])
                rows.append([s,g.fold.iat[0],a+'_'+b,i,j,u[l],v[r],ds[l,r]])
                if len(used)==2*min(len(u),len(v)):break
    return pd.DataFrame(rows,columns='person h pair a b left right distance'.split())
def calc(z,frame,ds,seed,arm):
    a,b,u,v=(frame[k].values for k in ['a','b','left','right'])
    f=z[u,a]-z[u,b];g=z[v,b]-z[v,a];pr=z.argmax(1)
    l,r=f>0,g>0;L,R=pr[u]==a,pr[v]==b
    assert np.all((~L)|l) and np.all((~R)|r)
    assert not np.any(f*g==0)
    rank=0.5*(1+np.sign(f+g));split=l&r;both=L&R
    assert (rank>=split).all()
    p=frame.assign(ds=ds,seed=seed,arm=arm,rank=rank,split=split,both=both,reverse=~l&~r,
        binAcc=.5*(l.astype(float)+r),multiAcc=.5*(L.astype(float)+R),lost=split.astype(float)-both,sl=l,sr=r)
    keys='ds h person pair close seed arm'.split()
    v=p.groupby(keys,as_index=False)[metrics+['sl','sr']].mean()
    v['rematch']=v.sl*v.sr;v['cov']=v.split-v.rematch
    assert np.max(abs(v.binAcc-(1+v.split-v.reverse)/2))<1e-12
    return v
metrics='rank split both reverse binAcc multiAcc lost'.split()
out=[];coverage=[]
for ds,types in cases.items():
    d,x,ev=dataset(ds);x=x[:,:,:3].copy()
    e=d.iloc[ev].reset_index(drop=True)
    train=greedy(d,x)
    val=greedy(e,x[ev])
    cover=[]
    for (h,typ),t in val.groupby(['h','pair']):
        other=train[(train.h!=h)&(train.pair==typ)]
        assert not set(other.person)&set(t.person)
        th=other.groupby('person').distance.median().median()
        val.loc[t.index,'threshold']=th
    val['close']=val.distance<=val.threshold
    val['ds']=ds
    coverage.append(val)
    for seed in range(31501,31507):
        old=seed<=31502
        arms=['P3','M3','X3','A3','W3','LS10']+(['P6','M6','S3','S6','R3m6','R6m3'] if old else [])
        folder=root/'results' if old else root/'results/repeat'
        scores={a:np.full((len(e),6),np.nan) for a in arms}
        for h in range(4):
            k=e.fold.values==h
            stem=f'{ds}_{h}_{seed}'
            info=np.load(folder/'design'/(stem+'.npz'))
            assert np.array_equal(e.person.values[k],info['subject']) and np.array_equal(e.y.values[k],info['y'])
            for a in arms:
                scores[a][k]=np.load(folder/'traces'/(stem+'_'+a+'.npz'))['logits']
        for a,z in scores.items():
            assert np.isfinite(z).all()
            out.append(calc(z,val,ds,seed,a))
t=pd.concat(out)
t.to_csv(here/'bridge_person.csv.gz',index=False)
pd.concat(coverage).to_csv(here/'bridge_pairs.csv.gz',index=False)
metrics+=['rematch','cov']
for ds,v in pd.concat(coverage).groupby('ds'):
    print(ds,len(v),v.close.sum(),v[v.close].person.nunique())
res=[];details=[]
rng=np.random.default_rng(310001)
for (ds,phase),s in [( (d,p),t[(t.ds==d)&mask] ) for d in cases for p,mask in [('all',t.seed>0),('pilot',t.seed<=31502),('extra',t.seed>31502)]]:
    arms=['M3-P3','M3-X3','M3-A3','P3-LS10','M3-W3']+(['M6-P6','S6-M6','S3-M3','mass_interaction','M6-M3','R3m6-M3','M6-R6m3','R6m3-M3','M6-R3m6','mass_direct','prior_direct','mass_prior_product'] if phase=='pilot' else [])
    x=s.set_index(['person','seed','pair','close','arm'])[metrics]
    get=lambda k:x.xs(k,level='arm')
    for name in arms:
        if name=='mass_interaction':delta=get('M6')-get('P6')-get('M3')+get('P3')
        elif name=='mass_direct':delta=(get('M6')-get('R6m3')+get('R3m6')-get('M3'))*.5
        elif name=='prior_direct':delta=(get('M6')-get('R3m6')+get('R6m3')-get('M3'))*.5
        elif name=='mass_prior_product':delta=get('M6')-get('R3m6')-get('R6m3')+get('M3')
        else:
            a,b=name.split('-');delta=get(a)-get(b)
        near=delta.xs(True,level='close')
        other=delta.xs(False,level='close')
        for desc,z in [('close',near),('common_close_minus_farther',(near-other).dropna())]:
            per=z.groupby(['person','seed']).mean()*100
            mean=per.groupby('person').mean()
            seq=per.groupby('seed').mean()
            details.append(seq.reset_index().assign(ds=ds,phase=phase,contrast=name,scope=desc))
            sim=mean.values[rng.integers(len(mean),size=(10000,len(mean)))].mean(1)
            for j,k in enumerate(metrics):
                res.append([ds,phase,desc,name,k,mean[k].mean(),len(mean),sum(seq[k]>1.e-10),*np.quantile(sim[:,j],[.025,.975])])
pd.DataFrame(res,columns='ds phase scope contrast metric effect_pp people positive_seeds q025 q975'.split()).to_csv(here/'bridge.csv',index=False)
pd.concat(details).to_csv(here/'bridge_seed.csv',index=False)

