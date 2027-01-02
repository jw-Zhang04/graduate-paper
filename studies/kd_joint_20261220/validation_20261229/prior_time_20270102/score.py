"""Full original evaluation lists, two paired seeds, resampling people within fixed libraries."""
from pilot_inputs import OUT,HERE,DATA,SEEDS,vt,mech,N,pd,np
from validation_20261229.collection_check import LABELS,evaluation
from devices import devices
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

CONTRASTS="""P6-CE P6-LS10 P6-Prior3 CEJ-CE P6J-P6 P6J-CE P6J-CEJ P6J-P6Perm P6J-P6A
P6A-P6 P6Perm-P6 P6J-LS10 P6J-Prior3 P6J-SFixed6 P6J-P6-CEJ+CE""".split()
for tag in ['CE','P6','P6J']:
    CONTRASTS.extend([f'{tag}_mean-{tag}',f'{tag}_max-{tag}',f'{tag}_mean-{tag}_max'])
for pool in ['mean','max']:
    CONTRASTS.extend([f'P6J_{pool}-P6_{pool}',f'P6_{pool}-CE_{pool}',f'P6J_{pool}-P6'])
for tag in ['P6','P6J']:
    CONTRASTS.extend(f'{tag}_{key}-{tag}' for key in ('Refit','Real','Pred','Perm'))
    CONTRASTS.extend(f'{tag}_Real-{tag}_{key}' for key in ('Refit','Pred','Perm'))
CONTRASTS+=['P6J_Real-P6','P6J_Real-P6_Real','P6J_Refit-P6_Refit']
METRICS=['F1','gait','stairs','NLL','walk','fix','harm']
POPS={'MW':DATA[:2],'all':DATA,**{ds:[ds] for ds in DATA}}


def read(ds):
    lab=LABELS[ds]
    acts=[lab.index(c) for c in ['walk','up','down','stairs'] if c in lab]
    k=len(lab)
    ev=evaluation(ds)
    ref=pd.read_csv(OUT/f'{ds}_ev.csv.gz')
    cols=['person','y','fold']+(['name','start_ns'] if ds=='AICOS' else [])
    np.testing.assert_array_equal(ev[cols],ref[cols])
    results,probes,devices_in,counts=[],[],[],[]
    for h in vt.FOLDS:
        t=ev[ev.fold==h].reset_index(drop=True)
        y=t.y.values
        for seed in SEEDS:
            name=f'{ds}_{h}_{seed}'
            with np.load(OUT/f'{name}.npz') as fit,np.load(mech.path(ds,h,seed,N,1)) as old,np.load(OUT/f'{name}_heads.npz') as head:
                for obj in [fit,old]:
                    for key in ['person','y']:np.testing.assert_array_equal(t[key],obj[key])
                scores={m:fit[m] for m in fit.files if m not in ('y','person')}
                assert len(scores)==12
                for a,b in [('CE','CE'),('P6','Prior6')]:
                    np.testing.assert_array_equal(scores[a],old[b])
                scores.update({m:old[m] for m in ['LS10','Prior3','SFixed6']})
                for tag in ['P6','P6J']:
                    probes.extend([[tag,*r] for r in head[tag+'_probe']])
                    for key in ['Refit','Real','Pred','Perm']:
                        m=tag+'_'+key
                        scores[m]=head[m]
                guess={m:a.argmax(1) for m,a in scores.items()}
                assert len(guess)==23
                if ds=='AICOS':
                    devices_in.append(t.assign(seed=seed,**guess))
                for m,a in scores.items():
                    nll=-log_softmax(a.astype(float),axis=1)[np.arange(len(y)),y]
                    for person,g in t.groupby('person'):
                        i=g.index.values
                        p=guess[m][i]
                        cm=np.bincount(y[i]*k+p,minlength=k*k).reshape(k,k)
                        n=cm.sum(1)
                        assert n.min()>0
                        r=100*cm.diagonal()/n
                        f1=(200*cm.diagonal()/(n+cm.sum(0))).mean()
                        ok=guess['P6'][i]==y[i]
                        w=100*np.isin(y[i],acts)/(len(acts)*n[y[i]])
                        fix=w[~ok & (p==y[i])].sum()
                        harm=w[ok & (p!=y[i])].sum()
                        results.append([ds,h,seed,person,m,f1,r[acts].mean(),r[acts[1:]].mean(),nll[i].mean(),r[acts[0]],fix,harm])
                        for c in acts:
                            counts.append([ds,h,seed,person,m,lab[c],*[(100*cm[c,lab.index(l)]/n[c] if l in lab else np.nan) for l in ['walk','up','down','stairs','run','sit','stand']]])
    if devices_in:
        devices(pd.concat(devices_in,ignore_index=True),['CE','P6','P6J','P6A','P6Perm','P6_Real','P6_Pred','P6_Refit','P6J_Real'],'P6').to_csv(HERE/'devices.csv',index=False,float_format='%.6f')
    return results,probes,counts


def contrasts(x):
    idx=['ds','h','seed','person']
    s={m:g.set_index(idx)[METRICS].sort_index() for m,g in x.groupby('method')}
    for m,q in s.items():
        np.testing.assert_allclose(q.gait-s['P6'].gait,q.fix-q.harm,atol=1e-10)
    rng=np.random.default_rng(20270102)
    boot={}
    for ds in DATA:
        n=x[x.ds==ds].person.nunique()
        boot[ds]=rng.multinomial(n,np.full(n,1/n),10000)/n
    rows=[]
    folds=[]
    for comp in CONTRASTS:
        if '+' in comp:
            d=s['P6J']-s['P6']-s['CEJ']+s['CE']
        else:
            a,b=comp.split('-')
            d=s[a]-s[b]
        assert not d.isna().any().any()
        for (ds,h),g in d.groupby(level=['ds','h']):
            folds.append([comp,ds,h,*g.mean()])
        person=d.groupby(level=['ds','person']).mean()
        mu=person.groupby(level='ds').mean()
        seedmu=d.groupby(level=['ds','seed']).F1.mean().unstack()
        samples={ds:boot[ds]@person.loc[ds].values for ds in DATA}
        for pop,libs in POPS.items():
            delta=mu.loc[list(libs)].mean()
            f=person.loc[list(libs)].F1
            interval=np.percentile(np.mean([samples[ds] for ds in libs],0),[2.5,97.5],axis=0)
            rows.append([comp,pop,len(f),(f>1e-8).sum(),(f< -1e-8).sum(),
                         *seedmu.loc[list(libs)].mean(),*delta,*interval.T.flatten()])
    names=['contrast','set','n','win','loss','s9101','s9201',*METRICS]+[m+s for m in METRICS for s in ('_lo','_hi')]
    pd.DataFrame(rows,columns=names).to_csv(HERE/'paired.csv',index=False,float_format='%.7f')
    pd.DataFrame(folds,columns=['contrast','ds','fold',*METRICS]).to_csv(HERE/'folds.csv',index=False,float_format='%.7f')


def main():
    out,probe,cm=map(lambda a:sum(a,[]),zip(*(read(ds) for ds in DATA)))
    ix=['ds','h','seed','person','method']
    x=pd.DataFrame(out,columns=ix+METRICS)
    assert len(x)==94*2*23 and not x.duplicated(ix).any()
    x.to_csv(OUT/'people.csv.gz',index=False)
    conf=pd.DataFrame(cm,columns=ix+['truth','walk','up','down','stairs','run','sit','stand'])
    conf.groupby(['ds','method','truth'])[list(conf)[6:]].mean().to_csv(HERE/'gait.csv',float_format='%.6f')
    table=x.groupby(['ds','method'])[METRICS].mean()
    comb=[]
    for pop,libs in POPS.items():
        comb.append(table.loc[list(libs)].groupby(level='method').mean().assign(group=pop).reset_index())
    tab=pd.concat(comb)
    tab.to_csv(HERE/'scores.csv',float_format='%.7f',index=False)
    q=pd.DataFrame(probe,columns=['net','ds','h','seed','person','pool','Q2','within'])
    q[['Q2','within']]=q[['Q2','within']].astype(float)
    assert len(q)==94*2*2*3
    q.to_csv(OUT/'probe.csv.gz',index=False)
    q.groupby(['ds','net','pool'])[['Q2','within']].mean().to_csv(HERE/'probe.csv',float_format='%.6f')
    contrasts(x)
    print(tab.pivot(index='method',columns='group',values='F1').round(3))
    print('All CE / Prior6 logits identical, 288 fits, 192 refits.')


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
