"""Compare a past-only mean to an oracle same-recording random draw including the current window."""
from check import V, np, pd, PAIRS, LABELS, SEEDS, report
from history_check import history
from validation_20261229.collection_check import evaluation
def main():
    rows=[]
    for ds,pairs in PAIRS.items():
        ev=evaluation(ds)
        for h in range(4):
            t=ev[ev.fold==h]
            smooth,_,_=history(t,ds)
            rec='trial' if ds=='MOT' else 'name'
            col,dt=('start',100) if ds=='MOT' else ('start_ns',2_000_000_000)
            rng=np.random.default_rng(1234+h)
            donors=np.zeros((2,32,len(t)),int)
            mask=np.zeros((2,len(t)),bool)
            for ix in t.groupby(['person',rec]).indices.values():
                assert t.y.values[ix].min()==t.y.values[ix].max()
                times=t[col].values[ix]
                count=0
                for j,k in enumerate(ix):
                    count=min(count+1,2) if j and times[j]-times[j-1]==dt else 0
                    if count:
                        others=ix[ix!=k]
                        picks=np.argsort(rng.random((32,len(others))),axis=1)[:,:count]
                        donors[:count,:,k]=others[picks].T
                        mask[:count,k]=True
            for seed in SEEDS:
                with np.load(V/f'runs/fixed/{ds}_{h}_{seed}_1200_w1.npz') as f:
                    for key in ('person','y'):np.testing.assert_array_equal(t[key],f[key])
                    for arm in ['CE','Prior3','Prior6']:
                        z=f[arm].astype(float)
                        native=z.argmax(1)==t.y.values
                        past=smooth(z).argmax(1)==t.y.values
                        drawn=z+(z[donors]*mask[:,None,:,None]).sum(0)
                        random=(drawn.argmax(2)==t.y.values).mean(0)
                        np.testing.assert_array_equal(native[~mask[0]],past[~mask[0]])
                        for p,ids in t.groupby('person').indices.items():
                            for left,right in pairs:
                                a,b=[LABELS[ds].index(l) for l in (left,right)]
                                def avg(x):
                                    return 50*sum(x[ids[t.y.values[ids]==k]].mean() for k in (a,b))
                                rows.append(dict(tag='adj',ds=ds,pair=left+'_'+right,arm=arm,seed=seed,fold=h,person=p,
                                        past_gain=avg(past)-avg(native),random_gain=avg(random)-avg(native),
                                        past_minus_random=avg(past)-avg(random),fix=avg(past&~native),harm=avg(~past&native)))
    report(rows,'adjacency')
    a=pd.read_csv(V/'runs'/ 'h2_h3_20270101'/'adjacency_seed.csv.gz')
    b=pd.read_csv(V/'runs'/ 'h2_h3_20270101'/'history_seed.csv.gz')
    r=a.merge(b,on=['ds','pair','person','seed','arm','fold'],validate='1:1')
    assert len(r)==len(a)==len(b)
    np.testing.assert_allclose(r.past_gain,r.smoothed_logits,atol=1e-8)
    np.testing.assert_allclose(r.past_gain,r.fix-r.harm,atol=1e-8)
if __name__=='__main__':main()
