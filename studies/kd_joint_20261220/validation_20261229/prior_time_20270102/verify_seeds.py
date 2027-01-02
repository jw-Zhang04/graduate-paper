"""Pool the same outer predictions in stages, preserving person and library weights."""
from pilot_inputs import OUT,HERE,DATA,SEEDS,EXTRA,N,vt,mech,pd,np
from validation_20261229.collection_check import LABELS,evaluation
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

METRICS=['F1','NLL','walk','stairs','walk_as_stairs','stairs_as_walk']
METHODS=['CE','LS10','P6','P6J','CE_max','LS10_max','P6_max','P6J_max','P6Perm','P6A']
PAIRS="""P6_max-P6 P6J-P6 P6J_max-P6_max CE_max-CE LS10_max-LS10 P6_max-CE_max P6_max-LS10_max
P6-CE P6-LS10 P6J_max-LS10_max P6J_max-P6 P6_max-P6-CE_max+CE P6_max-P6-LS10_max+LS10 P6J-P6Perm P6J-P6A P6Perm-P6 P6A-P6 P6J-CE P6J-LS10""".split()


def collect(ds):
    rows=[]
    ev=evaluation(ds)
    lab=LABELS[ds]
    k=len(lab)
    walk=lab.index('walk')
    stairs=[lab.index(a) for a in ('up','down','stairs') if a in lab]
    for h in vt.FOLDS:
        t=ev[ev.fold==h].reset_index(drop=True)
        for s in SEEDS+EXTRA:
            stem=f'{ds}_{h}_{s}'
            with np.load(mech.path(ds,h,s,N,1)) as old,np.load(OUT/f'{stem}_more.npz') as more:
                pred=dict(more)
                if s in SEEDS:
                    with np.load(OUT/f'{stem}.npz') as init:pred.update(init)
                else:
                    with np.load(OUT/f'{stem}_controls.npz') as control:
                        for c in ('person','y'):np.testing.assert_array_equal(control[c],t[c])
                        pred.update(control)
                for c in ('person','y'):
                    for obj in [old,pred,more]:np.testing.assert_array_equal(obj[c],t[c])
                np.testing.assert_array_equal(pred['P6'],old['Prior6'])
                pred.update(CE=old['CE'],LS10=old['LS10'])
            for m in METHODS:
                a=pred[m].astype(float)
                loss=-log_softmax(a,axis=1)[np.arange(len(a)),t.y]
                for p,g in t.groupby('person'):
                    i=g.index.values
                    cm=np.bincount(k*g.y.values+a[i].argmax(1),minlength=k*k).reshape(k,k)
                    n=cm.sum(1)
                    r=100*cm/n[:,None]
                    rows.append([ds,h,s,p,m,(200*cm.diagonal()/(n+cm.sum(0))).mean(),loss[i].mean(),
                                 r[walk,walk],r.diagonal()[stairs].mean(),r[walk,stairs].sum(),r[stairs,walk].mean(),
                                 *(list(r[walk,:]) if ds=='MOT' else [np.nan]*6)])
    return pd.DataFrame(rows,columns=['ds','fold','seed','person','method',*METRICS,*['walk_to_'+m for m in LABELS['MOT']]])


def main():
    x=pd.concat([collect(ds) for ds in DATA[:2]],ignore_index=True)
    assert len(x)==72*6*len(METHODS)
    x.to_csv(OUT/'six_people.csv.gz',index=False)
    old=pd.read_csv(OUT/'people.csv.gz')
    key=['ds','person','seed','method']
    paired=old.merge(x,on=key,validate='one_to_one')
    assert len(paired)==72*2*(len(METHODS)-1)
    for m in METRICS[:4]:
        np.testing.assert_allclose(paired[m+'_x'],paired[m+'_y'],atol=1e-7)
    means=x.groupby(['ds','method','seed']).mean(numeric_only=True).drop(columns=['fold','person'])
    means.to_csv(HERE/'seeds.csv',float_format='%.7f')
    rng=np.random.default_rng(20270102)
    weights={ds:rng.multinomial(n,np.full(n,1/n),10000)/n for ds,n in [('MOT',24),('WISDM',48)]}
    table=[]
    for stage,seeds in [('pilot',SEEDS),('next4',EXTRA),('six',SEEDS+EXTRA)]:
        z=x[x.seed.isin(seeds)]
        scores={m:g.set_index(['ds','person','seed'])[METRICS].sort_index() for m,g in z.groupby('method')}
        for pair in PAIRS:
            a,b,*rest=pair.replace('+','-').split('-')
            d=scores[a]-scores[b]
            if rest:d=d-scores[rest[0]]+scores[rest[1]]
            person=d.groupby(level=['ds','person']).mean()
            perseed=d.groupby(level=['ds','seed']).F1.mean().unstack()
            boot={ds:weights[ds]@person.loc[ds].F1.values for ds in DATA[:2]}
            for pop,ds in [('MOT',['MOT']),('WISDM',['WISDM']),('MW',list(DATA[:2]))]:
                mu=person.loc[ds].groupby(level='ds').mean().mean()
                f=person.loc[ds].F1
                seed=perseed.loc[ds].mean()
                lo,hi=np.percentile(np.mean([boot[k] for k in ds],axis=0),[2.5,97.5])
                table.append([stage,pair,pop,*mu,lo,hi,len(f),sum(f>1e-8),sum(f< -1e-8),sum(seed>0),len(seed)])
    cols=['stage','pair','group',*METRICS,'lo','hi','people','wins','losses','seed_wins','seeds']
    df=pd.DataFrame(table,columns=cols)
    df.to_csv(HERE/'sensitivity.csv',index=False,float_format='%.7f')
    print(df[df.group=='MW'][['stage','pair','F1','lo','hi','seed_wins']].round(3).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        main()
