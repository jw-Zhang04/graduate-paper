"""Paired HARBox analyses on locked predictions. CPU only, no raw data needed."""
from functools import lru_cache
from itertools import permutations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from collect import OUT, FOLDS, PANELS, SEEDS, POINTS, ARMS, SHUFFLES, K, score
from prepare import CLASSES

IX=['h','person','seed']
TOL=1e-9


@lru_cache(maxsize=2)
def draws(k):
    rng=np.random.default_rng(22122026)
    def wt(n):
        return rng.multinomial(n,np.ones(n)/n,size=25000)/n
    return wt(92),wt(k)


def describe(s):
    x=s.unstack('seed').sort_index()
    assert len(x)==92 and np.isfinite(x.to_numpy()).all()
    people,seed=draws(x.shape[1])
    y=x.mean(axis=1)
    lo,hi=np.percentile(((people @ x.values)*seed).sum(1),[2.5,97.5])
    folds=y.groupby('h').mean().values
    seeds=x.mean().values
    result=dict(mean=y.mean(),median=y.median(),lo=lo,hi=hi,down=sum(y < -TOL),up=sum(y > TOL),
                folds_down=sum(folds < -TOL),folds_up=sum(folds > TOL),
                seeds_down=sum(seeds < -TOL),seeds_up=sum(seeds > TOL),
                **{f'h{i}':a for i,a in enumerate(folds)})
    return result


def teachers(d,test):
    dfs=[]
    with np.load(OUT/'teacher_outputs.npz') as z:
        for h,v in permutations(FOLDS,2):
            tag=''.join(map(str,sorted([h,v])))
            ix=z['id'+tag]
            np.testing.assert_array_equal(ix,np.flatnonzero(d.fold.isin([h,v])))
            for p in PANELS:
                a=z[p+tag][d.fold.to_numpy()[ix]==v]
                np.testing.assert_allclose(a.sum(1),1,atol=1e-9)
                dfs.append(score(d[d.fold==v],np.log(a.clip(1e-9))).assign(panel=p,h=h,v=v))
    actual=pd.concat(dfs,ignore_index=True)
    actual.to_csv(OUT/'teacher_scores.csv',index=False)
    matched=pd.read_csv(OUT/'inner.csv.gz').query("arm=='CE' and step==600")
    assert matched.groupby(['h','v','person']).size().eq(3).all()
    full=test.query("arm=='CE' and step==600")
    summaries=[]
    for p,g in actual.groupby('panel'):
        assert g.groupby('person').size().eq(3).all()
        avg=g.groupby(['v','person']).F1.mean()
        for name,ref in [('CE46',matched.groupby(['v','person']).F1.mean()),
                         ('CE69',full.groupby(['h','person']).F1.mean().rename_axis(['v','person']))]:
            delta=(avg-ref).rename_axis(['h','person']).reset_index(name='f').assign(seed=0)
            stats=describe(delta.set_index(IX).f)
            passed=stats['mean']>=2 and stats['lo']>0 and stats['folds_up']>=3
            summaries.append(dict(panel=p,reference=name,teacher=avg.mean(),student=ref.mean(),passes=passed,**stats))
    pd.DataFrame(summaries).to_csv(OUT/'qualification.csv',index=False)


def arm(panel,name):
    return panel+name+('50' if name in ('E','P') else '')


def measurement(test):
    b=pd.read_csv(OUT/'response.csv')
    adversaries=pd.read_csv(OUT/'opponents.csv').set_index(['panel','h','seed'])
    ranking,response=[],[]
    for (p,h,s),bb in b.groupby(['panel','h','seed']):
        by=bb.set_index('arm')
        rivals=by.loc[SHUFFLES]
        a=test[(test.step==600)&(test.h==h)&(test.seed==s)]
        per=a.groupby('arm').F1.mean()
        info=adversaries.loc[p,h,s]
        metrics=['net_B','free_B','net_response','net_gain','batch_B','entropy','kl','norm2','under_V']
        for side in ['R']+(['X'] if 'X' in by.index else []):
            ref=rivals[metrics].mean() if side=='R' else by.loc[side,metrics]
            delta=by.loc['V',metrics]-ref
            if side=='X':
                for a,batch_name in [('entropy','batch_H'),('kl','batch_K'),('norm2','batch_L')]:
                    sign=1 if a=='kl' else -1
                    assert sign*delta[a]>=-1e-10
                    assert sign*(by.loc['V',batch_name]-by.loc['X',batch_name])>=-1e-10
            response.append(dict(panel=p,h=h,seed=s,against=side,main=True if side=='R' else info.main,
                V_B=by.loc['V','net_B'],other_B=ref.net_B,
                vs_each=(by.loc['V','net_B']>rivals.net_B).sum() if side=='R' else np.nan,
                V_F1=per[p+'V'],R_F1=per[[p+x for x in SHUFFLES]].mean(),**delta.to_dict()))
        for mode,names in [('V_R',['V',*SHUFFLES]),('R',SHUFFLES)]:
            train=by.loc[names,'net_B']
            f=per.loc[[p+i for i in names]].set_axis(names)
            pick=train.idxmax()
            best=f==f.max()
            assert train.nlargest(2).is_unique
            ranking.append(dict(panel=p,h=h,seed=s,menu=mode,pick=pick,above=f[pick]>f.mean(),
                pick_best=best[pick],random_best=best.mean(),random_above=(f>f.mean()).mean(),
                V_best=best.get('V',np.nan),gain=f[pick]-f.mean(),vs_V=f[pick]-per[p+'V'],
                rank_r=spearmanr(train,f).statistic))
    pd.DataFrame(response).to_csv(OUT/'response_pairs.csv',index=False)
    rank=pd.DataFrame(ranking)
    rank.to_csv(OUT/'ranking.csv',index=False)
    return rank

def compare(all_scores,rank):
    test=all_scores[all_scores.split=='test']
    bench=test[test.arm.isin(ARMS)]
    lock=pd.read_csv(OUT/'selected.csv')
    common=lock[lock.arm=='CE'][['h','step']]
    own=lock[['h','arm','step']]
    comparisons,levels=[],[]
    def record(t,purpose,p,policy,metric,terms):
        for pair in terms.split():
            l,r=pair.split('-')
            comparisons.append(dict(question=purpose,panel=p,policy=policy,metric=metric,
                                    pair=pair,**describe(t[l]-t[r])))
    for metric in ('F1','NLL','acc'):
        fixed=test[test.step==600].pivot(index=IX,columns='arm',values=metric)
        for p in PANELS:
            t=fixed[['CE']].copy()
            for label in ['E','P','V','A']:
                t[label]=fixed[arm(p,label)]
            t['R']=fixed[[p+x for x in SHUFFLES]].mean(1)
            for menu,method in [('V_R','pick'),('R','pickR')]:
                ids=rank[(rank.panel==p)&(rank.menu==menu)].set_index(['h','seed']).pick
                t[method]=[fixed.loc[(h,u,s),p+ids.loc[(h,s)]] for h,u,s in t.index]
            np.testing.assert_allclose(t.E-t.P,(t.E-t.V)+(t.V-t.R)+(t.R-t.A)+(t.A-t.P),atol=1e-10)
            record(t,'mechanism',p,'600',metric,'V-R E-P R-P V-P E-CE P-CE E-V R-A A-P pick-V pick-R pickR-R')
            for a in t:
                levels.append(dict(question='mechanism',panel=p,policy='600',metric=metric,arm=a,mean=t[a].mean()))
        if metric=='acc':
            continue
        choices={'own':bench.merge(own,on=['h','arm','step']),'common':bench.merge(common,on=['h','step'])}
        for step in POINTS:
            choices[str(step)]=bench[bench.step==step]
        for label,df in choices.items():
            wide=df.pivot(index=IX,columns='arm',values=metric)
            assert wide.shape==(92*6,len(ARMS)) and wide.notna().all().all()
            for p in PANELS:
                t=wide[['CE',*[a for a in ARMS if a.startswith(p)]]].rename(columns=lambda a:a.removeprefix(p))
                record(t,'application',p,label,metric,
                       'E25-CE P25-CE E50-CE P50-CE E25-P25 E50-P50 E50-E25 P50-P25')
                for a in t:
                    levels.append(dict(question='application',panel=p,policy=label,metric=metric,arm=a,mean=t[a].mean()))
    pd.DataFrame(levels).to_csv(OUT/'levels.csv',index=False)
    pd.DataFrame(comparisons).to_csv(OUT/'effects.csv',index=False)
    curves=all_scores[all_scores.arm.isin(ARMS)&all_scores.step.isin([300,600,1200])]
    levels=curves.groupby(['split','arm','step'])[['F1','NLL','acc']].mean()
    levels.to_csv(OUT/'curves.csv')
    late=[]
    for name,g in curves[curves.split=='test'].groupby('arm'):
        for metric in ('F1','NLL'):
            table=g.pivot(index=IX,columns='step',values=metric)
            fit=levels.loc[('fit',name),metric]
            delta=describe(table[1200]-table[600])
            assert abs(delta['mean']-(levels.loc[('test',name,1200),metric]-levels.loc[('test',name,600),metric]))<1e-10
            late.append(dict(arm=name,metric=metric,fit_change=fit[1200]-fit[600],**delta))
    pd.DataFrame(late).to_csv(OUT/'late.csv',index=False)


def contribution(a,b):
    # Symmetric two-order decomposition, as in independent_20261222/actions.py.
    da,db=[c.sum(-1)+c.sum(-2) for c in (a,b)]
    ta,tb=[c.diagonal(axis1=-2,axis2=-1) for c in (a,b)]
    fp=(ta+tb)/(da*db)
    change=(b-a)*(1-np.eye(K))
    pieces=change*((1/da+1/db-fp)[...,None]+fp[...,None,:])*(100/K)
    np.testing.assert_allclose(pieces.sum((-1,-2)),200*(ta/da-tb/db).mean(-1),rtol=0,atol=1e-10)
    return pieces.sum(-1)


def events(d,test):
    rows=[]
    with np.load(OUT/'decisions.npz') as z:
        for h in FOLDS:
            parts=d[d.fold==h]
            people,u=np.unique(parts.person,return_inverse=True)
            y=parts.y.to_numpy()
            def count(index,labels):
                return np.bincount(index,minlength=len(people)*labels).reshape(len(people),labels)
            n=count(K*u+y,K)
            for s in SEEDS:
                a=test[(test.h==h)&(test.seed==s)&(test.step==600)].set_index(['arm','person']).sort_index()
                prefix=f'fold{h}_{s}_'
                pred={name:z[prefix+name+'_600'] for name in a.index.get_level_values(0).unique()}
                cm={}
                for name,v in pred.items():
                    m=count((K*u+y)*K+v,K*K).reshape(-1,K,K)
                    f=200*np.mean(m.diagonal(axis1=1,axis2=2)/(m.sum(1)+m.sum(2)),1)
                    np.testing.assert_allclose(f,a.loc[name,'F1'].loc[people],atol=1e-9,rtol=0)
                    cm[name]=m
                for panel in PANELS:
                    def get(data,name):
                        if name=='R':
                            return np.stack([data[panel+i] for i in SHUFFLES])
                        return data['CE' if name=='CE' else arm(panel,name)][None,:]
                    for l,r in [('V','R'),('E','P'),('R','P'),('V','P'),('E','CE'),('P','CE')]:
                        left,right=get(pred,l),get(pred,r)
                        x,b=get(cm,l),get(cm,r)
                        points=contribution(x,b).mean(0)
                        def average(mask):
                            return np.mean([count((K*u+y)[m],K) for m in mask],0)
                        fixed=average((left==y)&(right!=y))
                        harmed=average((left!=y)&(right==y))
                        swap=average((left!=y)&(right!=y)&(left!=right))
                        net=fixed-harmed
                        np.testing.assert_allclose(net,(x-b).diagonal(axis1=-2,axis2=-1).mean(0),atol=1e-10)
                        rows.append(pd.DataFrame(dict(panel=panel,h=h,seed=s,pair=l+'-'+r,
                            person=people.repeat(K),truth=np.tile(CLASSES,len(people)),n=n.ravel(),
                            fixed=fixed.ravel(),harmed=harmed.ravel(),net=net.ravel(),swap=swap.ravel(),
                            points=points.ravel())))
    df=pd.concat(rows,ignore_index=True)
    df.to_csv(OUT/'events.csv.gz',index=False)
    keys=['panel','pair','truth']
    totals=df.groupby(keys)[['n','fixed','harmed','net','swap']].sum()
    summary=pd.DataFrame([dict(zip(keys,key),**describe(g.set_index(IX).points))
                          for key,g in df.groupby(keys)]).set_index(keys)
    totals.join(summary).to_csv(OUT/'actions.csv')
    check=pd.read_csv(OUT/'effects.csv').query("question=='mechanism' and metric=='F1'").set_index(keys[:2])
    sums=summary['mean'].groupby(level=[0,1]).sum()
    np.testing.assert_allclose(sums,check.loc[sums.index,'mean'],rtol=0,atol=1e-10)


if __name__=='__main__':
    d=pd.read_csv(OUT/'windows.csv.gz')
    results=pd.read_csv(OUT/'scores.csv.gz')
    test=results[results.split=='test']
    teachers(d,test)
    ranking=measurement(test)
    compare(results,ranking)
    events(d,test)
    print('verified per-person predictions and paired analyses')
