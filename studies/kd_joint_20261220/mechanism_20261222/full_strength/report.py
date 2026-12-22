"""Recompute paired classification results, training responses and randomization uncertainty."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
KEY=['panel','h','seed']
DS=dict(KU='KU',MOT='MOT',WISDM='WISDM',strong='MOT',deep='WISDM',HB_tree='HB',HB_deep='HB')
N=12
TOL=1e-9


def windows(name):
    if name=='HB':
        return pd.read_csv(ROOT/'harbox_20261222/results/windows.csv.gz')
    return pd.read_csv(ROOT/'selection/results'/name/'evaluation.csv.gz')


def collect(plan):
    cache=ROOT.parents[1]/'data/harbox_20261222/legal'
    tables,decisions=[],{}
    for key,g in plan:
        label='{}_{}_{}'.format(*key)
        stem=cache/label
        with np.load(stem.with_suffix('.npz')) as f:
            t=pd.read_csv(stem.with_suffix('.csv')).set_index('arm')
            assert set(t.index)==set(f.files)-{'labels','P'}
            assert t.models.eq(len(f.files)-1).all() and all(tuple(a)==key for a in t[KEY].values)
            assert t[['column_error','odds_error','previous_error']].max().lt([2e-7,1e-6,1e-9]).all()
            lookup={}
            for row in g.sort_values('draw').itertuples():
                F,S=lookup.setdefault(row.donor,('E','V') if row.moved==0 else ('F'+str(row.draw),'S'+str(row.draw)))
                assert tuple(f['labels'][row.draw])==(F,S)
            # P,E,V, then F0..F11 and S0..S11. Keep repeated assignments at their sampled weight.
            names=['E','V',*f['labels'].T.ravel()]
            decisions[label]=np.stack([f['P'],*[f[x] for x in names]])
            tables.append(t.loc[names].reset_index().assign(position=np.arange(1,len(names)+1)))
    train=pd.concat(tables,ignore_index=True)
    assert train.groupby('panel').eager.any().all()
    train.to_csv(HERE/'training.csv.gz',index=False)
    np.savez_compressed(HERE/'decisions.npz',**decisions)


def measurements(test,z,r,tag):
    people,u=np.unique(test.person,return_inverse=True)
    y=test.y.to_numpy()
    k=y.max()+1
    assert z.shape==(3+2*N,len(y)) and z.max()<k and z.dtype==np.uint8
    n=len(people)
    count=np.bincount(((np.arange(len(z))[:,None]*n+u)*k*k+k*y+z).ravel(),minlength=len(z)*n*k*k)
    cm=count.reshape(len(z),n,k,k)
    assert cm.sum(3).min()>0
    f=200*(cm.diagonal(axis1=2,axis2=3)/(cm.sum(2)+cm.sum(3))).mean(2)
    P,E,V=f[:3]
    F,S=np.split(f[3:],2)
    effects={'E-F':E-F,'V-S':V-S,'interaction':(E-F)-(V-S),'F-P':F-P,'E-P':(E-P)[None]}
    np.testing.assert_allclose(effects['interaction'],(E-V)-(F-S),atol=1e-10)
    levels=pd.DataFrame(dict(**tag,person=people,P=P,E=E,V=V,F=F.mean(0),S=S.mean(0)))
    summary=dict(**tag,windows=len(y),n=n)
    correct=z==y
    r=r.sort_values('position')
    assert np.array_equal(r.position,np.arange(1,3+2*N))
    for name,i,j in [('E-F',1,slice(3,3+N)),('V-S',2,slice(3+N,None)),('F-P',slice(3,3+N),0),('E-P',1,0)]:
        fixed=np.sum(correct[i]&~correct[j],axis=-1).mean()
        harmed=np.sum(~correct[i]&correct[j],axis=-1).mean()
        summary[name+'_fixed']=fixed
        summary[name+'_harmed']=harmed
        summary[name+'_net']=fixed-harmed
        if name in ('E-F','V-S'):
            for field in ('net_B','free_B','net_gain'):
                x=r[field].to_numpy()
                diff=x[i-1]-x[j.start-1:None if j.stop is None else j.stop-1]
                assert len(diff)==N
                summary[name+'_'+field]=diff.mean()
    for name,x in effects.items():
        summary[name+'_F1']=float(x.mean())
        summary[name+'_mc_var']=float(x.mean(1).var(ddof=1)/N) if len(x)>1 else 0.
    assert abs(summary['E-P_net']-summary['E-F_net']-summary['F-P_net'])<1e-8
    summary['interaction_net']=summary['E-F_net']-summary['V-S_net']
    return levels,summary


def paired(plan):
    train=pd.read_csv(HERE/'training.csv.gz').groupby(KEY)
    tables={ds:windows(ds) for ds in set(DS.values())}
    people,rows=[],[]
    with np.load(HERE/'decisions.npz') as file:
        assert len(file.files)==len(train)==len(plan)==7*24
        for (p,h,s),g in plan:
            d=tables[DS[p]]
            z=file[f'{p}_{h}_{s}']
            row,stat=measurements(d[d.fold==h],z,train.get_group((p,h,s)),dict(panel=p,h=h,seed=s))
            stat.update(g[['n','forced','locked','kept','distance','scaled_distance','moved','unique']].mean().rename({'n':'train_people'}))
            stat['can_reassign']=int(g.ways.iloc[0])>1
            stat['nonidentity_draws']=int((g.moved>0).sum())
            assert stat['can_reassign']==(stat['forced']<stat['train_people'])
            people.append(row)
            rows.append(stat)
    f=pd.concat(people,ignore_index=True)
    assert not f.duplicated(KEY+['person']).any()
    f.to_csv(HERE/'people.csv.gz',index=False)
    c=pd.DataFrame(rows)
    c.to_csv(HERE/'cells.csv',index=False)
    return f,c

def report(f,c):
    rng=np.random.default_rng(20261223)
    def wt(n):
        return rng.multinomial(n,np.ones(n)/n,size=25000)/n
    ix=['h','person','seed']
    draws={k:(wt(n),wt(6)) for k,n in [('KU',18),('MOT',24),('WISDM',48),('HB',92)]}
    output=[]
    for name in ('E-F','V-S','interaction','F-P','E-P'):
        data={}
        for panel,t in f.groupby('panel'):
            t=t.set_index(ix)
            cells=c[c.panel==panel].set_index(['h','seed']).sort_index()
            diff=t.E-t.F-t.V+t.S if name=='interaction' else t[name[0]]-t[name[2]]
            actual=cells[name+'_F1']
            np.testing.assert_allclose(diff.groupby(['h','seed']).mean(),actual,atol=1e-9)
            w,seed=draws[DS[panel]]
            a=diff.unstack('seed')
            assert a.shape==(w.shape[1],6) and a.notna().all().all()
            by=a.mean(1)
            folds,seeds=by.groupby('h').mean(),a.mean()
            net=cells[name+'_net'].sum()
            mc_var=((cells.n/cells.n.sum())**2*cells[name+'_mc_var']).sum()
            boot=((w @ a.values)*seed).sum(1)
            data[panel]=by.values,boot,net,mc_var
            lo,hi=np.quantile(boot,[.025,.975])
            output.append(dict(panel=panel,pair=name,n=len(by),mean=by.mean(),lo=lo,hi=hi,person_mean=by.mean(),
                down=sum(by < -TOL),up=sum(by > TOL),folds_down=sum(folds < -TOL),folds_up=sum(folds > TOL),
                seeds_down=sum(seeds < -TOL),seeds_up=sum(seeds > TOL),mc_se=np.sqrt(mc_var),net=net))
        for teacher,panels in [('all_tree',['KU','MOT','WISDM','HB_tree']),('all_deep',['strong','deep','HB_deep'])]:
            ys,sim,net,mc=zip(*(data[key] for key in panels))
            all_people=np.concatenate(ys)
            lo,hi=np.quantile(np.mean(sim,axis=0),[.025,.975])
            output.append(dict(panel=teacher,pair=name,n=len(all_people),mean=np.mean([x.mean() for x in ys]),
                lo=lo,hi=hi,person_mean=all_people.mean(),down=sum(all_people < -TOL),
                up=sum(all_people > TOL),mc_se=np.sqrt(sum(mc))/len(mc),net=sum(net)))
    summary=pd.DataFrame(output)
    old=pd.read_csv(ROOT/'harbox_20261222/results/combined.csv').query("pair=='E-P'").set_index(['panel','scope'])
    for x in summary.query("pair=='E-P' and not panel.str.startswith('all')",engine='python').itertuples():
        p='deep' if x.panel in ('strong','deep','HB_deep') else 'tree'
        ds=DS[x.panel]
        ref=old.loc[p,'HARBox' if ds=='HB' else ds]
        assert abs(x.mean-ref['mean'])<1e-9 and x.down==ref.down and x.up==ref.up
    summary.to_csv(HERE/'effects.csv',index=False)
    train=[]
    for panel,t in c.groupby('panel'):
        for name in ('E-F','V-S'):
            row=dict(panel=panel,pair=name,can_reassign=t.can_reassign.sum())
            for field in ('net_B','free_B','net_gain'):
                x=t[name+'_'+field]
                row[field]=x.mean()
                row[field+'_up']=sum(x>1e-10)
                row[field+'_folds_up']=sum(x.groupby(t.h).mean()>1e-10)
            train.append(row)
    pd.DataFrame(train).to_csv(HERE/'training_summary.csv',index=False)
    print('verified',len(c),'cells and',len(f),'person-seed records')
    print(summary.query("pair=='interaction'").round(4).to_string(index=False))


if __name__=='__main__':
    design=pd.read_csv(HERE/'assignments.csv',dtype={'ways':str}).groupby(KEY)
    assert len(design)==168 and design.size().eq(N).all()
    if '--collect' in sys.argv:
        collect(design)
    report(*paired(design))
