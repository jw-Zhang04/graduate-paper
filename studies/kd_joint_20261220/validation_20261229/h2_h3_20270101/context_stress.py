"""Single-class recordings and synthetic boundary stress. Never present joins as observed transitions."""
from check import D,R,V,np,pd,SEEDS,report
from history_check import history
from validation_20261229.collection_check import evaluation
def f1(y,z):
    c=np.bincount(6*y+z.argmax(1),minlength=36).reshape(6,6)
    return (200*c.diagonal()/(c.sum(1)+c.sum(0))).mean()
def joins(t,ds):
    rec,ts,dt=('trial','start',100) if ds=='MOT' else ('name','start_ns',2_000_000_000)
    ends=[]
    for loc in t.groupby(rec).indices.values():
        y=t.y.values[loc]
        assert np.unique(y).size==1
        for seg in np.split(loc,np.flatnonzero(np.diff(t[ts].values[loc])!=dt)+1):
            if len(seg)>=2:ends.append([*seg[:2],*seg[-2:],y[0]])
    a=np.array(ends)
    left,right=np.where(a[:,None,4]!=a[None,:,4])
    pairs=6*a[left,4]+a[right,4]
    assert len(np.unique(pairs))==30
    w=1/np.bincount(pairs)[pairs]
    return a[left,2:4],a[right,:2],w/w.sum()*100
def run():
    rows=[]
    for ds in ['MOT','AICOS']:
        ev=evaluation(ds)
        for h in range(4):
            t=ev[ev.fold==h]
            smooth,_,_=history(t,ds)
            groups=[]
            for p,ix in t.groupby('person').indices.items():
                groups.append((p,ix,*joins(t.iloc[ix],ds)))
            for seed in SEEDS:
                with np.load(V/f'runs/performance/outer/{ds}_{h}_{seed}_w1.npz') as f:
                    for key in ('person','y'):np.testing.assert_array_equal(t[key],f[key])
                    for arm in ['CE','LowKD','Prior3','Prior6']:
                        logits=f[arm].astype(float)
                        pooled=smooth(logits)
                        for person,ix,old,new,w in groups:
                            y=t.y.values[ix]
                            z=logits[ix]
                            b0,b1=f1(y,z),f1(y,pooled[ix])
                            before=z[old]
                            current=z[new]
                            sim=np.stack([before.sum(1)+current[:,0],before[:,1]+current.sum(1)],axis=1)
                            single=w@(current.argmax(2)==y[new])
                            mixed=w@(sim.argmax(2)==y[new])
                            rows.append(dict(ds=ds,tag='performance',pair='six',arm=arm,person=person,seed=seed,fold=h,
                                             single=b0,pooled=b1,gain=b1-b0,first=single[0],mixed_first=mixed[0],
                                             delta_first=mixed[0]-single[0],second=single[1],mixed_second=mixed[1],
                                             delta_second=mixed[1]-single[1]))
    report(rows,'context')
if __name__=='__main__':run()
