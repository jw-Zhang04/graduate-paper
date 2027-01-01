"""Post-hoc control. Causal in time only, single-action recording boundaries known."""
from check import (np,pd,score,report,SEEDS,V,PAIRS,LABELS,feat,direction)
def history(t,ds):
    key='trial' if ds=='MOT' else 'name'
    col,dt=('start',100) if ds=='MOT' else ('start_ns',2_000_000_000)
    ids=np.arange(len(t))
    prev=ids.copy()
    for loc in t.groupby(['person',key]).indices.values():
        steps=np.diff(t[col].values[loc])
        assert (steps>=dt).all()
        prev[loc[1:]]=np.where(steps==dt,loc[:-1],loc[1:])
    pp=prev[prev]
    def smooth(x):
        pieces=[x.astype(float),x[prev].astype(float),x[pp].astype(float)]
        pieces[1][ids==prev]=np.nan
        pieces[2][prev==pp]=np.nan
        return np.nanmean(pieces,axis=0)
    return smooth,int((ids!=prev).sum()),int((prev!=pp).sum())

def main():
    from validation_20261229.teachers import load
    rows=[]
    for ds,pairs in PAIRS.items():
        d,_,x,t,q=load(ds)
        fx=feat(x.double(),ds).numpy()
        fq=feat(q.double(),ds).numpy()
        for first,second in pairs:
            a,b=[LABELS[ds].index(l) for l in (first,second)]
            for h in range(4):
                it=t.fold==h
                test=t[it]
                mask=test.y.isin([a,b]).to_numpy()
                sub=test[mask]
                smooth,_,_=history(test,ds)
                _,one,two=history(sub,ds)
                c=fq[it]@direction(ds,fx,d,a,b,h)
                for seed in SEEDS:
                    with np.load(V/f'runs/fixed/{ds}_{h}_{seed}_1200_w1.npz') as f:
                        for col in ('person','y'):np.testing.assert_array_equal(f[col],test[col])
                        for arm in ['CE','Prior3','Prior6']:
                            z=f[arm].astype(float)
                            single,context,both=[score(ds,first+'_'+second,sub,r[mask],u[mask],z[mask],a,b,arm)
                                             for u,r in [(z,c),(z,smooth(c)),(smooth(z),smooth(c))]]
                            for s,v,w in zip(single,context,both):
                                assert s['person']==v['person']==w['person']
                                rows.append(dict(tag='past',ds=ds,pair=s['pair'],arm=arm,person=s['person'],seed=seed,fold=h,
                                    raw=s['recall'],cue_auc=s['cue_auc'],history_auc=v['cue_auc'],
                                    cue_delta=v['cue_auc']-s['cue_auc'],past_cue_vs_single=v['plus']-s['plus'],
                                    past_cue_vs_native=v['vs_native'],smoothed_logits=w['recall']-s['recall'],
                                    add_cue_to_smooth_head=w['cue_gain'],both_vs_smoothed_logits=w['vs_native']))
                print(ds,first,h,len(sub),one,two,flush=True)
    report(rows,'history')
if __name__=='__main__':main()
