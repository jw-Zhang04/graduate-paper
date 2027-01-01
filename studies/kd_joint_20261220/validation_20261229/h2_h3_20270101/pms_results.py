"""Paired P/M/S comparisons. Only exact same data, width, budget and random streams."""
from gait_gap import V, OUT as D, SIZES, LABELS, SEEDS, evaluation, np, pd, account, stair_scores, stair_change, boot_weights
ROOT=V/'runs'/D.name/'pms'


def destination(ev,labels,score_a,score_b,a,b):
    mask=ev.y.isin([labels.index('up'),labels.index('down')]).to_numpy()
    d={}
    for name in ['walk','run','sit','stand']:
        i=labels.index(name)
        fix=score_b.third_loss & score_a.stair_recall & (b[mask]==i)
        lost=score_a.third_loss & score_b.stair_recall & (a[mask]==i)
        d['third_'+name]=fix.astype(float)-lost.astype(float)
    d['third_wrong_switch']=(score_b.third_loss & ~score_a.pair_win).astype(float)-(score_a.third_loss & ~score_b.pair_win).astype(float)
    change=pd.DataFrame(d).groupby(level=[0,1]).mean().groupby(level=0).mean()
    return 100*change


def collect(ds):
    ev=evaluation(ds)
    labels=LABELS[ds]
    targets=[];audit=[];tables=[]
    for seed in SEEDS:
        for w in (1,2):
            logits={a:np.full((len(ev),len(labels)),np.nan) for a in ['P3','P6','M3','M6','S3','S6']}
            for h in range(4):
                name=f'{ds}_{h}_{seed}'
                if w==1:
                    targets.append(pd.read_csv(ROOT/f'{name}_targets.csv').assign(ds=ds,h=h,seed=seed))
                    if seed==9101:
                        audit.append(pd.read_csv(ROOT/f'{name}_replay.csv').assign(ds=ds,h=h,seed=seed))
                mask=ev.fold.to_numpy()==h
                with np.load(ROOT/f'{name}.npz') as m,np.load(V/f'runs/fixed/{name}_1200_w{w}.npz') as r:
                    for z in (m,r):
                        for field in ('y','person'):
                            np.testing.assert_array_equal(z[field],ev[field][mask])
                    for ax in '36':
                        logits['M'+ax][mask]=m[f'M{ax}_w{w}']
                        logits['S'+ax][mask]=r['SFixed'+ax]
                        logits['P'+ax][mask]=r['Prior'+ax]
            assert all(np.isfinite(z).all() for z in logits.values())
            decisions={k:stair_scores(ev,labels,z) for k,z in logits.items()}
            guesses={k:z.argmax(1) for k,z in logits.items()}
            deltas={}
            for ax in '36':
                for step in ('MP','SM','SP'):
                    a,b=[k+ax for k in step]
                    f=account(ev,labels,guesses[a],guesses[b],None)
                    d=stair_change(decisions[a],decisions[b])
                    flux=destination(ev,labels,decisions[a],decisions[b],guesses[a],guesses[b])
                    np.testing.assert_allclose(flux.iloc[:,:4].sum(axis=1),d.third_net,atol=1e-10)
                    np.testing.assert_allclose(flux.third_wrong_switch+d.third_net,-d.third_loss,atol=1e-10)
                    deltas[ax,step]=f.join(d).join(flux)
                keys=['F1','stair_recall','third_loss','pair_win','walk_to_target_pp']
                np.testing.assert_allclose(deltas[ax,'MP'][keys]+deltas[ax,'SM'][keys],deltas[ax,'SP'][keys],atol=1e-10)
            for step in ('MP','SM','SP'):
                deltas['6-3',step]=deltas['6',step]-deltas['3',step]
            for (axis,step),frame in deltas.items():
                tables.append(frame.rename_axis('person').reset_index().assign(ds=ds,seed=seed,width=w,axis=axis,step=step))
    out=pd.concat(tables,ignore_index=True)
    assert len(out)==SIZES[ds]*6*2*9 and not out.isna().any().any()
    return out,pd.concat(targets),pd.concat(audit)


def main(datasets=('AICOS','MOT')):
    tab,tar,audit=[pd.concat(p,ignore_index=True) for p in zip(*(collect(d) for d in datasets))]
    tab.to_csv(ROOT/'decisions.csv.gz',index=False)
    assert (audit.flips==0).all() and len(audit)==32*len(datasets)
    audit.to_csv(D/'pms_replay.csv',index=False)
    fields=['mean_err','mass_err','b_mean','b_sd','b_hi','hi_mass','prior','M_abs','S_abs','S_hi','S_lo']
    assert np.max(abs(tar.S_hi+tar.S_lo))<1e-7
    tar['true']=tar.apply(lambda r:LABELS[r.ds][r.y],axis=1)
    tar['dest']=tar.apply(lambda r:LABELS[r.ds][r.rival],axis=1)
    tar.groupby(['ds','axis','true','dest'])[fields].mean().to_csv(D/'pms_targets.csv',float_format='%.9g')
    print('Max errors:',tar[['mean_err','mass_err']].max().to_dict())
    cols=['ds','width','axis','step']
    ref=pd.read_csv(D/'gait_gap.csv')
    rows=[]
    weights=boot_weights({d:range(SIZES[d]) for d in datasets},10000)
    for key,s in tab.groupby(cols):
        vals=s.drop(columns=cols)
        p=vals.drop(columns='seed').groupby('person').mean()
        seeds=vals.drop(columns='person').groupby('seed').mean()
        mean=p.mean()
        ds,w,a,k=key
        if k=='SP':
            contrast='interaction' if a=='6-3' else f'SFixed{a}-Prior{a}'
            prev=ref[(ref.width==w)&(ref.ds==ds)&(ref.budget=='1200')&(ref.contrast==contrast)].set_index('metric')['mean']
            np.testing.assert_allclose(mean[prev.index],prev,atol=1e-7)
        lo,hi=np.quantile(weights[ds]@p.to_numpy(),[.025,.975],axis=0)
        for j,name in enumerate(p):
            value=p[name].values
            loo=(value.sum()-value)/(len(value)-1)
            rows.append(dict(zip(cols,key))|dict(metric=name,mean=mean[name],lo=lo[j],hi=hi[j],
                n=len(value),positive=sum(value>1e-8),negative=sum(value< -1e-8),
                median=np.median(value),loo_min=loo.min(),loo_max=loo.max(),
                seed_pos=sum(seeds[name]>1e-8),seed_neg=sum(seeds[name]<-1e-8),
                **{f's{s}':v for s,v in seeds[name].items()}))
    pd.DataFrame(rows).to_csv(D/'pms_results.csv',index=False,float_format='%.9g')


if __name__=='__main__':
    main()
