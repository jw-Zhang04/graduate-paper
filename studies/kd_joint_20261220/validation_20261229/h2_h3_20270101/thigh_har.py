"""Follow-up only: do later windows with a better rigid fit also have fewer real HAR errors?"""
from thigh import V, OUT, D, np, pd, evaluation
from validation_20261229.collection_check import SEEDS

def run():
    d=pd.read_csv(OUT/'thigh_later.csv')
    t=evaluation('MOT')
    keys=['person','y','trial','start','fold']
    d=d.merge(t[keys].assign(row=np.arange(len(t))),on=keys,validate='one_to_one')
    assert len(d)==1196
    assert d.groupby(['person','trial']).size().min()>=4
    arms=['CE','Prior3','Prior6','SFixed6']
    for arm in arms:
        hits=np.full((len(t),len(SEEDS)),np.nan)
        rivals=hits.copy()
        walks=hits.copy()
        for h in range(4):
            kept=t.fold.values==h
            for j,seed in enumerate(SEEDS):
                with np.load(V/f'runs/fixed/MOT_{h}_{seed}_1200_w1.npz') as f:
                    for key in ('person','y'):np.testing.assert_array_equal(f[key],t[key][kept])
                    call=f[arm].argmax(1)
                    hits[kept,j]=call==f['y']
                    rivals[kept,j]=call==(1-f['y'])
                    walks[kept,j]=call==2
        assert np.isfinite(hits).all()
        if arm=='CE':
            d['CE_to_opposite']=100*rivals[d.row].mean(1)
            d['CE_to_walk']=100*walks[d.row].mean(1)
        d[arm]=100*hits[d.row].mean(1)
    d['Prior6-CE']=d.Prior6-d.CE
    d['Prior6-Prior3']=d.Prior6-d.Prior3
    rows=[]
    for (p,y,j),s in d.groupby(['person','y','trial']):
        # Compare the two halves by rank, omit the middle window if odd.
        for ctrl in ('fit','rms','fit_within_rms'):
            if ctrl=='fit_within_rms':
                # Two strata by acceleration energy; balance high/low fit counts within each.
                strata=np.array_split(s.rms.argsort().to_numpy(),2)
                pairs=[q[s.fit.values[q].argsort()] for q in strata]
            else:pairs=[s[ctrl].argsort().to_numpy()]
            low=np.concatenate([q[:len(q)//2] for q in pairs])
            high=np.concatenate([q[-(len(q)//2):] for q in pairs])
            assert not set(low)&set(high) and len(low)==len(high)>0
            for key in arms+['Prior6-CE','Prior6-Prior3','CE_to_opposite','CE_to_walk']:
                rows.append(dict(person=p,y=y,trial=j,contrast=ctrl,arm=key,
                                 low=s[key].values[low].mean(),high=s[key].values[high].mean()))
    s=pd.DataFrame(rows)
    s['difference']=s.high-s.low
    s.to_csv(OUT/'thigh_har_records.csv',index=False)
    wt=np.random.default_rng(3001).multinomial(24,np.ones(24)/24,10000)/24
    stats=[]
    for (contrast,arm),v in s.groupby(['contrast','arm']):
        for key,g in [('stairs',v),('up',v[v.y==1]),('down',v[v.y==0])]:
            z=g.groupby('person')[['low','high','difference']].mean()
            assert len(z)==24
            lo,hi=np.quantile(wt@z.difference.values,[.025,.975])
            stats.append(dict(action=key,contrast=contrast,arm=arm,low=z.low.mean(),high=z.high.mean(),
                delta=z.difference.mean(),lo=lo,hi=hi,positive=(z.difference>1e-10).sum()))
    table=pd.DataFrame(stats)
    table.to_csv(D/'thigh_har.csv',index=False,float_format='%.8g')
    print(table.query("action=='down' and contrast!='rms'").round(3).to_string(index=False))
if __name__=='__main__':run()
