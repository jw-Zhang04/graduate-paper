"""Directly compare all arms on held people. No test-time access to class group or teacher."""
from coarse_training import D, RUN, OUT, mech, np, pd, LABELS, cases, matrices, N
from scipy.special import log_softmax
from threadpoolctl import threadpool_limits

METRICS=['F1','error','NLL','walk','stairs','walk_to_stairs','stairs_to_walk','cross_error','motion_F1','static_F1']
PAIRS=['P6-LS10','Group-LS10','Coarse-LS10','P6-Group','P6-Coarse','P6-Reverse','Coarse-Group',
       'Group-CE','Group-P3','P6-P3','Coarse-P3','P6-CE']
SETS={'MOT':['MOT'],'WISDM':['WISDM'],'MW':['MOT','WISDM'],'AICOS':['AICOS']}


def collect():
    records,targets=[],[]
    for ds,h,seed,stem in cases():
        lab=LABELS[ds]
        k=len(lab)
        static=np.isin(lab,['sit','stand'])
        cross=static[:,None]!=static[None,:]
        walk=lab.index('walk')
        stairs=[lab.index(s) for s in ['up','down','stairs'] if s in lab]
        with np.load(OUT/f'{stem}_inputs.npz') as src:
            m=matrices(ds,src['prior'])
        p=m['P6'].astype(float)
        c=m['Coarse'].astype(float)
        u=np.eye(k)*.9+.1/k
        assert abs(((p-c)*(c-u)).sum())<2e-8
        def share(mask):
            return 100*np.square((c-u)[mask]).sum()/np.square((p-u)[mask]).sum()
        targets.append([ds,h,seed,share(slice(None)),share(~static),100*p[cross].sum()/k,100*u[cross].sum()/k,
                        100*p[walk,static].sum(),100*p[walk,stairs].sum(),100*p[walk,lab.index('run')]])
        with np.load(RUN/f'{stem}.npz') as new,np.load(mech.path(ds,h,seed,N,1)) as old:
            for key in ['y','person']:np.testing.assert_array_equal(new[key],old[key])
            np.testing.assert_array_equal(new['P6'],old['Prior6'])
            people,y=new['person'],new['y']
            arms={key:new[key] for key in m}
            arms.update(LS10=old['LS10'],CE=old['CE'],P3=old['Prior3'])
        for key,v in arms.items():
            pred=v.argmax(1)
            nll=-log_softmax(v.astype(float),axis=1)[np.arange(len(y)),y]
            for person in np.unique(people):
                i=people==person
                cm=np.bincount(k*y[i]+pred[i],minlength=k*k).reshape(k,k)
                count=cm.sum(1)
                assert count.min()>0
                rec=100*cm/count[:,None]
                f1=200*cm.diagonal()/(cm.sum(0)+count)
                records.append([ds,h,seed,person,key,f1.mean(),100-rec.diagonal().mean(),nll[i].mean(),rec[walk,walk],rec.diagonal()[stairs].mean(),
                                rec[walk,stairs].sum(),rec[stairs,walk].mean(),rec[cross].sum()/k,f1[~static].mean(),f1[static].mean()])
    target=pd.DataFrame(targets,columns=['ds','fold','seed','coarse_share','motion_share','P6_cross','LS_cross',
                                        'walk_to_static','walk_to_stairs','walk_to_run'])
    target.to_csv(D/'targets.csv',index=False,float_format='%.7f')
    ix=['ds','fold','seed','person','model']
    x=pd.DataFrame(records,columns=ix+METRICS)
    assert len(x)==(72*6+22*2)*7 and not x.duplicated(ix).any() and not x.isna().any().any()
    x.to_csv(RUN/'people.csv.gz',index=False)
    return x


def compare(x):
    av=x.groupby(['ds','model'])[METRICS].mean()
    tab=pd.concat([av.loc[libs].groupby('model').mean().assign(group=g) for g,libs in SETS.items()])
    tab.to_csv(D/'means.csv',float_format='%.7f')
    rng=np.random.default_rng(20270102)
    boot={}
    for lib in ['MOT','WISDM','AICOS']:
        n=x[x.ds==lib].person.nunique()
        boot[lib]=rng.multinomial(n,np.full(n,1/n),10000)/n
    models={name:t.set_index(['ds','person','seed'])[METRICS].sort_index() for name,t in x.groupby('model')}
    results,rep=[],[]
    for pair in PAIRS:
        a,b=pair.split('-')
        diff=models[a]-models[b]
        people=diff.groupby(level=['ds','person']).mean()
        byseed=diff.groupby(level=['ds','seed']).F1.mean()
        for group,libs in SETS.items():
            avg=people.loc[libs].groupby(level=0).mean().mean()
            f=people.loc[libs].F1
            s=byseed.loc[libs].groupby(level='seed').mean()
            sims=np.mean([boot[l]@people.loc[l].F1.values for l in libs],axis=0)
            results.append([pair,group,*avg,*np.quantile(sims,[.025,.975]),len(f),sum(f>1e-8),sum(f< -1e-8),sum(s>0),len(s)])
            rep.extend([[pair,group,k,v] for k,v in s.items()])
    cols=['pair','group',*METRICS,'lo','hi','n','wins','losses','seed_wins','seeds']
    out=pd.DataFrame(results,columns=cols)
    out.to_csv(D/'paired.csv',index=False,float_format='%.7f')
    pd.DataFrame(rep,columns=['pair','group','seed','delta_F1']).to_csv(D/'seed.csv',index=False,float_format='%.7f')
    orig=pd.read_csv(D.parent/'prior_time_20270102/sensitivity.csv')
    for group in ['MOT','WISDM','MW']:
        ref=orig.query('stage=="six" and pair=="P6-LS10" and group==@group')
        np.testing.assert_allclose(out.query('pair=="P6-LS10" and group==@group').F1.values,ref.F1.values,atol=1.e-7)
    print(tab.reset_index().pivot(index='model',columns='group',values='F1').round(4))
    print(out[out.group=='MW'][['pair','F1','lo','hi','NLL','wins','losses','seed_wins']].round(4).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1):
        compare(collect())
