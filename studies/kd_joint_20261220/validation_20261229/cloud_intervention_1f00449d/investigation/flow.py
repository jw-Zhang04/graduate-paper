"""Descriptive transitions at the designated and competing decision boundaries. Source paired evaluation."""
from prepare import *
from scipy.spatial.distance import cdist
from readout import main,contrasts,seeds,runs
cols=['pair','full','third','D_to_C','C_to_D','O_to_C','C_to_O','D_to_O','O_to_D','netDC','netOC','netDO']
def match(ds):
    t,x=get(ds)
    labels=LABELS[ds].split()
    a=x[:,:,:3].reshape(len(t),-1).astype(float)
    a/=np.sqrt((a*a).mean(1,keepdims=True))
    gyro=np.sqrt(np.mean(x[:,:,3:].astype(float)**2,(1,2)))
    rows=[]
    for (p,dev),g in t.groupby(['person','device']):
        for u,v in [('walk','down'),('walk','up'),('walk','stairs'),('sit','stand')]:
            if v not in labels:continue
            i=labels.index(u);j=labels.index(v)
            li=g.index[g.y==i].to_numpy();ri=g.index[g.y==j].to_numpy()
            if not len(li)*len(ri):continue
            d=cdist(a[li],a[ri])/np.sqrt(300)
            used=set()
            for idx in np.argsort(d.reshape(-1),kind='stable'):
                l,r=divmod(idx,len(ri));L=li[l];R=ri[r]
                if L in used or R in used:continue
                used.update((L,R))
                gy=abs(np.log(gyro[L])-np.log(gyro[R])) if min(gyro[L],gyro[R])>0 else np.nan
                rows.append((ds,g.fold.iloc[0],p,dev,u+'_'+v,i,j,L,R,d[l,r],gy))
                if len(used)==2*min(d.shape):break
    f=pd.DataFrame(rows,columns='ds h person device action i j left right distance gyro_gap'.split())
    for (h,pair),q in f.groupby(['h','action']):
        train=f[(f.h!=h)&(f.action==pair)]
        assert set(train.person).isdisjoint(q.person)
        for nm in ['distance','gyro_gap']:
            f.loc[q.index,nm+'_th']=train.groupby('person')[nm].median().median()
    f['close']=f.distance<=f.distance_th
    f['high']=np.where(f.gyro_gap.notna(),(f.gyro_gap>f.gyro_gap_th).astype(float),np.nan)
    return t,f
def states(z,r):
    idx=np.r_[r.left.values,r.right.values]
    y=np.r_[r.i.values,r.j.values];op=np.r_[r.j.values,r.i.values]
    m=z[idx,y]-z[idx,op]
    assert not np.any(m==0)
    return np.where(z[idx].argmax(1)==y,0,np.where(m<0,1,2))
def steps(new,old):
    mean=lambda v:v.reshape(2,-1).mean(0)*100
    move=lambda p,q:mean((old==p)&(new==q))
    diff=lambda p:mean((new==p).astype(float)-(old==p).astype(float))
    C,D,O=0,1,2
    a,b,c,d,e,f=[move(*t) for t in [(D,C),(C,D),(O,C),(C,O),(D,O),(O,D)]]
    assert np.array_equal(-diff(D),a-b+e-f) and np.array_equal(diff(C),a-b+c-d)
    return np.column_stack([-diff(D),diff(C),diff(O),a,b,c,d,e,f,a-b,c-d,e-f])
def build():
    pp=[];coverage=[]
    for ds in FILES:
        t,f=match(ds);coverage.append(f)
        for h,q in f.groupby('h'):
            idx=t.index[t.fold==h];s=f'{ds}_{h}'
            if not (runs/(s+'.npz')).exists():continue
            assert np.array_equal(t.loc[idx,'row'],np.load(runs/(s+'.npz'))['eval_idx'])
            for seed in seeds:
                if not (runs/(s+f'_{seed}_M6.npz')).exists():continue
                stateset={}
                for a in ['P3','M3','P6','M6','Plus','Minus']:
                    z=np.full((len(t),t.y.nunique()),np.nan)
                    z[idx]=np.load(runs/f'{s}_{seed}_{a}.npz')['logits']
                    stateset[a]=states(z,q)
                estimates={a+'-'+b:steps(stateset[a],stateset[b]) for a,b in contrasts}
                estimates['I']=estimates['M6-P6']-estimates['M3-P3']
                for a,est in estimates.items():
                    z=q[['ds','person','action','close','high']].assign(contrast=a,seed=seed)
                    z[cols]=est
                    pp.append(z)
    pd.concat(coverage).to_csv(OUT/'pair_index.csv.gz',index=False)
    return pd.concat(pp)
def summarize(p):
    parts=[]
    for v in ['close','far','near_minus_far','high_minus_low_close']:
        z=p if v in ['close','far','near_minus_far'] else p[p.close]
        key='high' if v=='high_minus_low_close' else 'close'
        g=z.groupby(['ds','contrast','person','action','seed',key])[cols].mean()
        if v in ['close','far']:g=g.xs(v=='close',level=key)
        elif key=='high':g=(g.xs(1.,level=key)-g.xs(0.,level=key)).dropna()
        else:g=(g.xs(True,level=key)-g.xs(False,level=key)).dropna()
        parts.append(g.reset_index().assign(scope=v))
    pp=pd.concat(parts);pp.to_csv(OUT/'flow_actions.csv.gz',index=False)
    t=pp.groupby(['scope','contrast','ds','person','seed'])[cols].mean().reset_index()
    t.to_csv(OUT/'flow_people.csv',index=False)
    ag=t.groupby(['scope','contrast','ds'])[cols].mean().reset_index()
    sets=ag[ag.ds.isin(main)].groupby(['scope','contrast'])[cols].mean().reset_index().assign(ds='main')
    agg=pd.concat([ag,sets])
    agg.to_csv(OUT/'flow_summary.csv',index=False)
    n=t.groupby(['scope','ds']).person.nunique().unstack()
    print(n);n.to_csv(OUT/'flow_coverage.csv')
    print(agg.query("scope=='close' and (ds=='main' or contrast=='I')")[['ds','contrast','pair','full','third','netDC','netOC','netDO']].round(4).to_string(index=False))
    # Bootstrap subjects jointly for each paired effect. Fixed action support within person and scope.
    ret=[];rng=np.random.default_rng(43765)
    for (scope,c),z in t.groupby(['scope','contrast']):
        draws=[];centers=[]
        for ds,f in z.groupby('ds'):
            a=f.groupby('person')[cols].mean().values
            b=a[rng.integers(len(a),size=(5000,len(a)))].mean(1)
            if ds in main:draws.append(b);centers.append(a.mean(0))
            for j,key in enumerate(cols):ret.append([scope,c,ds,key,a[:,j].mean(),*np.quantile(b[:,j],[.025,.975])])
        if len(draws)==3:
            for j,key in enumerate(cols):ret.append([scope,c,'main',key,np.mean(centers,0)[j],*np.quantile(np.mean(draws,0)[:,j],[.025,.975])])
    pd.DataFrame(ret,columns='scope contrast ds metric mean lo hi'.split()).to_csv(OUT/'flow_intervals.csv',index=False)
if __name__=='__main__':summarize(build())
