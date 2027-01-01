"""Exploratory lag statistic chosen after observing time-shift sensitivity."""
from scipy.stats import wasserstein_distance
from impact_formal import np,pd,data,signals,summarize,D,OUT,V
from check import auc


def odd(x,lag,floor=0):
    m=np.linalg.norm(x,axis=2)
    u=x/m[:,:,None]
    turn=np.sum(np.diff(u,axis=1)**2,axis=2)
    # Sensitivity: continuously downweight the direction when magnitude is tiny.
    if floor:
        weight=np.minimum(m/floor,1)**2
        turn*=weight[:,1:]*weight[:,:-1]
    return score(m,turn,lag)


def score(m,turn,lag):
    b=m[:,1:]*m[:,:-1]
    a=turn[:,lag:-lag]
    left=(a*b[:,:-2*lag]).sum(1)
    right=(a*b[:,2*lag:]).sum(1)
    return (left-right)/(left+right)


def check_position(t,ds,calls,val):
    # Match the earlier terminal-window sensitivity test in RESIDUAL.md.
    rows=[]
    for (p,r),tab in t[t.action=='down'].groupby(['person','trial']):
        ids=tab.sort_values('start').index.to_numpy()
        trims=[('all',0,0),('inner1',1,1)]
        if ds=='MOT': trims.extend([('inner3',3,3),('drop_first3',3,0),('drop_last3',0,3)])
        for name,left,right in trims:
            j=ids[left:len(ids)-right]
            n=len(j)//3
            if not n: continue
            i=j[np.argsort(val[j])]
            for trial in (['pooled',str(r)] if ds=='MOT' else ['pooled']):
                rows.append(dict(ds=ds,trial=trial,keep=name,person=p,n=n,
                    total=calls[i[:n]].sum()-calls[i[-n:]].sum()))
    s=pd.DataFrame(rows).groupby(['ds','trial','keep','person'])[['total','n']].sum().reset_index()
    s['diff']=s.pop('total')/s.pop('n')
    return s


def main():
    pairs=[];stats=[];records=[];effects=[]
    sensitivity=[]
    for ds in ['AICOS','MOT']:
        t,x,lab=data(ds)
        k=lab.index('down')
        calls=np.zeros(len(t))
        for h in range(4):
            sub=t[t.fold==h]
            for seed in (9101,9102,9103,9201,9202,9203):
                with np.load(V/f'runs/fixed/{ds}_{h}_{seed}_1200_w1.npz') as z:
                    np.testing.assert_array_equal(z['y'][sub['loc']],sub.y)
                    calls[sub.index]+=100*(z['CE'][sub['loc']].argmax(1)==k)/6
        for lag,floor in [(1,0),(2,0),(4,0),(6,0),(8,0),(4,.5)]:
            val=odd(x,lag,floor)
            np.testing.assert_allclose(val,-odd(x[:,::-1],lag,floor),atol=1e-10)
            if (lag,floor)==(4,0):
                np.testing.assert_allclose(signals(t,x)['odd'],val,atol=1e-10)
                sensitivity.append(check_position(t,ds,calls,val))
                # Only natural windows, compare low and high thirds within the same recording.
                for (p,y,r),tab in t.groupby(['person','action','trial']):
                    size=len(tab)//3
                    if size<1: continue
                    ids=tab.index.to_numpy()
                    ix=ids[np.argsort(val[ids])]
                    effects.append(dict(ds=ds,person=p,action=y,n=size,
                           diff=calls[ix[:size]].mean()-calls[ix[-size:]].mean()))
                records.append(t[['person','trial','y','action','fold']].assign(ds=ds,value=val,down=calls))
            for p,part in t.groupby('person'):
                vals={name:val[group.index] for name,group in part.groupby('action')}
                meta=dict(ds=ds,person=p,lag=lag,floor=floor)
                for name,u in vals.items():
                    stats.append(meta|dict(action=name,avg=u.mean(),q10=np.quantile(u,.1),q50=np.median(u),
                                          q90=np.quantile(u,.9),negative_pct=100*np.mean(u<0)))
                for name in ['walk','up']:
                    a,b=vals[name],vals['down']
                    z=np.r_[a,b]
                    wd=wasserstein_distance(a,b)
                    rev=wasserstein_distance(-a,b)
                    pairs.append(meta|dict(pair=name+'_down',gap=a.mean()-b.mean(),
                        auc=auc(z,np.arange(len(z))<len(a)),ba=50*((a>0).mean()+(b<0).mean()),
                        native_dist=wd,rev_dist=rev,diff_dist=rev-wd))
    pd.concat(records).to_csv(OUT/'impact'/'marker_windows.csv.gz',index=False)
    summarize(pd.DataFrame(stats),['ds','action','lag','floor'],'marker_stats')
    summarize(pd.DataFrame(pairs),['ds','pair','lag','floor'],'marker_pairs')
    ef=pd.DataFrame(effects)
    ef['sum']=ef['diff']*ef.n
    p=ef.groupby(['ds','action','person'])[['sum','n']].sum().reset_index()
    p['low_minus_high']=p.pop('sum')/p.pop('n')
    overall=summarize(p,['ds','action'],'marker_errors')
    pos=summarize(pd.concat(sensitivity),['ds','trial','keep'],'marker_position')
    np.testing.assert_allclose(pos.query("trial=='pooled' and keep=='all'")['mean'],
                               overall.query("action=='down'")['mean'])


if __name__=='__main__':
    main()
