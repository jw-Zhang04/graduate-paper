"""Within-recording gradient of true down recall. Re-use the exact natural trial strata."""
from lag_marker import odd, data, summarize, np, pd, V, OUT, D
from validation_20261229.collection_check import SEEDS


def report(ds):
    t,x,labels=data(ds)
    k=labels.index('down')
    signal=odd(x,4)
    rows=[]
    for w in [1,2]:
        arms=[a+b for a in 'PMS' for b in '36']+['CE']
        calls=pd.DataFrame(0.,columns=arms,index=t.index)
        for h in range(4):
            sub=t[t.fold==h]
            for seed in SEEDS:
                with np.load(V/f'runs/fixed/{ds}_{h}_{seed}_1200_w{w}.npz') as r, np.load(
                        OUT/f'pms/{ds}_{h}_{seed}.npz') as mids:
                    for z in (r,mids):
                        for key in ('person','y'):
                            np.testing.assert_array_equal(z[key][sub['loc']],sub[key])
                    for a in arms:
                        if a=='CE': val=r[a]
                        elif a[0]=='M': val=mids[f'{a}_w{w}']
                        else: val=r[('Prior' if a[0]=='P' else 'SFixed')+a[1]]
                        calls.loc[sub.index,a]+=100*(val[sub['loc']].argmax(1)==k)/len(SEEDS)
        for a in '36':
            for i,j in ('MP','SM','SP'):
                calls[i+j+a]=calls[i+a]-calls[j+a]
        for (p,y),group in t.groupby(['person','action']):
            low=[];high=[]
            for _,s in group.groupby('trial'):
                j=len(s)//3
                if not j:continue
                ix=s.index.values[np.argsort(signal[s.index])]
                low.extend(ix[:j]);high.extend(ix[-j:])
            if not low:continue
            a,b=calls.loc[low].mean(),calls.loc[high].mean()
            for model in calls:
                rows.append(dict(ds=ds,width=w,action=y,person=p,arm=model,
                            low=a[model],high=b[model],difference=a[model]-b[model]))
    return pd.DataFrame(rows)


if __name__=='__main__':
    s=summarize(pd.concat([report(ds) for ds in ['AICOS','MOT']]),['ds','width','action','arm'],'marker_pms')
    old=pd.read_csv(D/'marker_errors.csv')
    new=s.query('width==1 and arm=="CE" and field=="difference"')
    np.testing.assert_allclose(old.set_index(['ds','action'])['mean'].sort_index(),
                              new.set_index(['ds','action'])['mean'].sort_index(),atol=1e-6)
