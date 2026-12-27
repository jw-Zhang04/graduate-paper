"""Independently read Dot's 20261227 ZIP. Never execute or extract its code or weights."""
from collections import defaultdict
from io import BytesIO
from itertools import combinations
from zipfile import ZipFile
import json
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from score import HERE, LABELS, SEEDS, manifest, weights

DEST = HERE / 'review'
BASE = 'cpu_outputs_v1/'
FOLDS = range(4)
ACTIONS = ['walk','run','sit','stand','stairs']


def read(i, path):
    return archive.read(root[i] + path)


def table(i, path):
    return pd.read_csv(BytesIO(read(i,path)), compression='gzip' if path.endswith('.gz') else None)


def arrays(i, path):
    return np.load(BytesIO(read(i,path+'.npz')), allow_pickle=False)


def f1(y, p, k, w=None):
    hit = np.bincount(y, weights=(p==y) if w is None else w*(p==y), minlength=k)
    return 200*hit/(np.bincount(y,weights=w,minlength=k)+np.bincount(p,weights=w,minlength=k))


def verify_choices(ds,ev):
    people = ev.groupby('person').h.first()
    plans = {}
    for i in (1,13,19):
        prefix = BASE+'inner/'+ds if i==1 else ds+'/inner'
        x = pd.concat([table(i,f'{prefix}/{a}{b}_{seed}.csv.gz')
                       for a,b in combinations(FOLDS,2) for seed in [24101,24102]])
        assert (np.sort(x[['a','b','h','v']],axis=1)==np.arange(4)).all()
        assert (x.person.map(people)==x.v).all()
        if i==1:
            x['arm'] = x.config.str.split('_').str[0]
            x['rank'] = x.config.str.split('_').str[1].fillna('0').astype(int)
            frozen = table(i,BASE+f'cpu_selection/{ds}_locked.csv')
        else:
            if i==13:
                x['arm'] = 'KDlow'
            strength = 'lam' if i==13 else 'eps'
            x['rank'] = x[strength].map({v:r for r,v in enumerate(sorted(x[strength].unique()))})
            frozen = table(i,f'{ds}/locked.csv')
            if i==13:
                frozen['arm']='KDlow'
            assert (frozen[strength]==np.sort(x[strength].unique())[frozen['rank']]).all()
        keys = ['h','arm','rank','steps']
        assert not x.duplicated(keys+['person','seed']).any()
        stats=x.groupby(keys).F1.agg(['size','mean']).reset_index()
        assert (stats['size']==2*(len(people)-stats.h.map(people.value_counts()))).all()
        assert len(stats)=={1:400,13:48,19:96}[i]
        for mode in (['step','tuned'] if i==1 else ['grid']):
            z = stats if mode!='step' else stats[stats['rank']==0]
            best=z.sort_values(['mean','steps','rank'],ascending=[False,True,True]).drop_duplicates(['h','arm'])
            plan=frozen[frozen['mode']==mode] if i==1 else frozen
            joint=plan.merge(best,on=keys,validate='1:1')
            assert len(joint)==len(plan)==len(best)
            np.testing.assert_allclose(joint.F1,joint['mean'],atol=1e-8,rtol=0)
        plans[i]=frozen
    return plans


def calibrate(ds, ev, plan):
    # Independent source-only refit. Verify each validation subject belongs to the remaining fold.
    pool=defaultdict(list)
    for a,b in combinations(FOLDS,2):
        for seed in (24101,24102):
            with arrays(21,f'{ds}/source/{a}{b}_{seed}') as file:
                for h,v in [(h,v) for h in FOLDS if h not in (a,b) for v in FOLDS if v not in (a,b,h)]:
                    tag=f'h{h}_'
                    group=ev[ev.h==v]
                    for field in ('person','y'):
                        np.testing.assert_array_equal(file[tag+field],group[field])
                    for arm in ('Mass','LS'):
                        pool[h,arm].append((file[tag+arm],group.y.values,group.person.values))
    locked=table(21,'temperatures.csv').query('ds==@ds').merge(plan,on=['h','arm','eps','steps'],validate='1:1')
    assert len(locked)==8
    temps={}
    for row in locked.itertuples():
        z,y,p=map(np.concatenate,zip(*pool[row.h,row.arm]))
        _,idx,n=np.unique(p,return_inverse=True,return_counts=True)
        z=z.astype(float)
        def objective(t):
            return np.average(-log_softmax(z/t,axis=1)[np.arange(len(y)),y],weights=1/n[idx])
        val=minimize_scalar(objective,bounds=(.25,4),method='bounded',options={'xatol':1e-11})
        assert val.success and abs(val.x-row.temperature)<2e-6
        temps[row.h,row.arm]=val.x
    return temps


def evaluate(ds):
    ev=manifest(ds)
    plans=verify_choices(ds,ev)
    temps=calibrate(ds,ev,plans[19])
    names=LABELS[ds].split()
    k=len(names)
    remap=np.array([ACTIONS.index(a if a in ACTIONS else 'stairs') for a in names])
    for h,group in ev.groupby('h'):
        primary=plans[1][plans[1].h==h]
        low=plans[13][plans[13].h==h].iloc[0]
        grid=plans[19][plans[19].h==h].set_index('arm')
        same=grid.eps.nunique()==1 and grid.steps.nunique()==1
        for seed in SEEDS:
            key=f'fold{h}_{seed}'
            path=f'{ds}/outer/{key}'
            z={}
            def check(file):
                for field in ('person','y'):
                    np.testing.assert_array_equal(file[field],group[field])
            with arrays(1,BASE+f'outer/{ds}/{key}') as f:
                check(f)
                for u in primary.itertuples():
                    tag=u.arm if u.mode=='tuned' else 'step_'+u.arm
                    z[tag]=f[f'{key}_{u.config}_{u.steps}']
            a=json.loads(read(13,path+'_audit.json'))
            assert (low.steps,low.lam)==(a['steps'],a['lam'])
            assert set(a['train_people']).isdisjoint(group.person)
            with arrays(13,path) as f:
                check(f)
                z['KDlow']=f['z']
            a=json.loads(read(19,path+'_audit.json'))
            assert sorted(u['arm'] for u in a['fit']+a['reused'])==['LS','Mass']
            for u in a['fit']+a['reused']:
                assert (u['steps'],u['eps'])==tuple(grid.loc[u['arm'],['steps','eps']])
            with arrays(19,path) as f:
                check(f)
                for arm in ('Mass','LS'):
                    z[arm+'Grid']=f[arm]
                    z[arm+'Cal']=f[arm].astype(float)/temps[h,arm]
            path=f'cells/{ds}/{key}'
            with arrays(18 if seed in SEEDS[:2] else 22,path) as f:
                check(f)
                for arm in ['TCN_CE','TCN_Mass','TCN_Raw50','TCN_KD50']:
                    z[arm]=f[arm]
            if seed in SEEDS[:2]:
                with arrays(20,path) as f:
                    check(f)
                    ids=f['source_ids'].ravel()
                    t,person,w=f['train_y'][ids],f['train_person'][ids],f['source_weight']
                    assert not np.any(f['train_fold']==h) and set(person).isdisjoint(group.person)
                    for src in ('3','6','Delta'):
                        z['Mass'+src]=f['Mass'+src]
                        pred=f['q'+src].argmax(1)
                        for p in np.unique(person):
                            ix=person==p
                            teachers.append((ds,h,seed,p,src,f1(t[ix],pred[ix],k,w[ix]).mean()))
                with arrays(3,path) as f:
                    check(f)
                    for arm in ('T1D1','T1D2','T2D1','T2D2'):
                        z[arm]=f[arm]
            for person,ii in group.groupby('person').indices.items():
                y=group.y.values[ii]
                act=remap[y]
                loss,ok,top,escape,rank={},{},{},{},{}
                for arm,full in z.items():
                    score=full[ii].astype(float)
                    pred=score.argmax(1)
                    ok[arm]=pred==y
                    lp=log_softmax(score,axis=1)
                    br=((np.exp(lp)-np.eye(k)[y])**2).sum(1)
                    loss[arm]=-lp[np.arange(len(y)),y]
                    top[arm]=pred
                    rank[arm]=1+(score>score[np.arange(len(y)),y,None]).sum(1)
                    lp[np.arange(len(y)),pred]=-np.inf
                    escape[arm]=-np.logaddexp.reduce(lp,axis=1)
                    action=f1(act,remap[pred],5)
                    results.append((ds,h,seed,person,arm,len(ii),f1(y,pred,k).mean(),100*ok[arm].mean(),
                                    loss[arm].mean(),br.mean(),100*(rank[arm]<=2).mean(),rank[arm].mean(),*action))
                for l,r in pairs:
                    if l not in z or r not in z: continue
                    d=loss[l]-loss[r]
                    fix=ok[l]&~ok[r]
                    harm=ok[r]&~ok[l]
                    masks=[ok[l]&ok[r],~ok[l]&~ok[r],fix,harm]
                    attribution=[np.mean(d*m) for m in masks]
                    assert abs(sum(attribution)-d.mean())<1e-10
                    # On joint misses, p(y)=(1-p(top))*p(y|not top).
                    both=masks[1]
                    aligned=both & (top[l]==top[r])
                    budget=escape[l]-escape[r]
                    second=(rank[l]==2).astype(float)-(rank[r]==2)
                    extra=[np.mean(field*mask) for mask in (both,aligned)
                           for field in (np.ones(len(y)),budget,d-budget,second,rank[l]-rank[r])]
                    capped=[np.mean(np.minimum(loss[l],-np.log(c))-np.minimum(loss[r],-np.log(c))) for c in (.01,.05)]
                    flows.append((ds,h,seed,person,l+'-'+r,same,100*fix.mean(),100*harm.mean(),d.mean(),
                                  *attribution,*capped,*extra))


pairs=[('Residual','KD'),('Residual','KDlow'),('Residual','Mass'),('P2','Mass'),('Signal','Mass'),
       ('Mass','Raw50'),('Mass','KD'),('Mass','KDlow'),('Mass','CE'),('MassGrid','Mass'),
       ('MassGrid','KDlow'),('MassGrid','LSGrid'),('MassCal','LSCal'),('Mass6','Mass3'),
       ('Mass6','MassDelta'),('TCN_Mass','TCN_Raw50'),('TCN_Mass','TCN_CE'),('T1D1','T2D2'),
       ('step_Residual','step_KD'),('step_Residual','step_Mass'),('step_P2','step_Mass')]


def summarize(x):
    levels=x.groupby(['ds','arm']).mean(numeric_only=True)[['F1','acc','NLL','Brier','top2','rank',*ACTIONS]]
    levels=pd.concat([levels,pd.concat({'All':levels.groupby('arm').mean()},names=['ds'])])
    values=x.set_index(['ds','h','seed','person','arm'])[levels.columns]
    rows=[]
    for l,r in pairs:
        delta=values.xs(l,level='arm')-values.xs(r,level='arm')
        draws=[]
        for ds,d in delta.groupby('ds'):
            blocks=d.groupby(['h','seed']).mean()
            count=d.reset_index().groupby('h').person.nunique().to_numpy()
            if len(blocks)==24:
                draws.append(weights(ds,count)@blocks.to_numpy())
        avg=delta.groupby('ds').mean()
        positive=(delta.groupby(['ds','person']).mean()>1e-9).sum()
        q=(.0125,.9875) if l=='MassGrid' and r in ('LSGrid','Mass') else (.025,.975)
        lo,hi=np.quantile(np.mean(draws,axis=0),q,axis=0) if draws else np.full((2,len(avg.columns)),np.nan)
        for j,c in enumerate(avg):
            rows.append((l+'-'+r,c,avg[c].mean(),(avg[c]>0).sum(),positive[c],lo[j],hi[j],*avg.loc[list(LABELS),c]))
    return levels.reset_index(),pd.DataFrame(rows,columns=['pair','metric','delta','positive_ds','positive_people','lo','hi',*LABELS])


if __name__=='__main__':
    teachers,results,flows=[],[],[]
    with ZipFile(sys.argv[1]) as archive:
        root={int(p.split('/')[2][:2]):'/'.join(p.split('/')[:3])+'/' for p in archive.namelist() if '/研究/' in p}
        for ds in LABELS:
            evaluate(ds)
            print(ds,'validated')
    keys=['ds','h','seed','person']
    x=pd.DataFrame(results,columns=keys+['arm','n','F1','acc','NLL','Brier','top2','rank',*ACTIONS])
    assert x.query("arm=='KD'").n.sum()==38267*6
    assert not x.duplicated(keys+['arm']).any() and x.notna().all().all()
    teacher=pd.DataFrame(teachers,columns=keys+['source','F1'])
    src=teacher.groupby(['ds','source']).F1.mean().unstack()
    src.loc['All']=src.mean()
    extra=[prefix+field for prefix in ('miss_','same_') for field in ('share','escape','conditional','second','rank')]
    flow=pd.DataFrame(flows,columns=keys+['pair','same_grid','fix','harm','NLL','both_correct','both_wrong','fixed','broken','cap01','cap05',*extra])
    np.testing.assert_allclose(flow.both_wrong,flow.miss_escape+flow.miss_conditional,atol=1e-10)
    levels,comp=summarize(x)
    DEST.mkdir(exist_ok=True)
    main=['CE','KD','KDlow','DKD','DIST','BT','P2','Signal','Residual','Raw50','Mass','MassGrid']
    levels[levels.arm.isin(main)].drop(columns=['rank','top2','Brier']).to_csv(
        DEST/'baselines.csv',index=False,float_format='%.7f')
    comp[~comp.pair.str.contains('LS')].to_csv(DEST/'differences.csv',index=False,float_format='%.11g')
    for name,df in [('people',x),('flows',flow),('levels',levels),('internal_pairs',comp),('teacher',src.reset_index())]:
        df.to_csv(DEST/(name+('.csv.gz' if name in ('people','flows') else '.csv')),index=False,float_format='%.11g')
    print(src.round(4))
    print(comp.query("metric=='F1'").round(4).to_string(index=False))
