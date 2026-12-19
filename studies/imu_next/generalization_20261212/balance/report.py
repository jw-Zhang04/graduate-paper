"""Audit equality within every fit, use joint test-participant and complete-rotation draws."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

O=Path(__file__).resolve().parent
P=O.parent
sys.path.insert(0,str(P))
from paired import DRAWS,counts,estimate

SEEDS=np.arange(9401,9443)
ARMS=['shared_pair','fixed_pairs','mixed_pairs','all_six']
PAIRS={'coverage':(3,2),'change_pair':(2,1),'total_people':(2,0)}
METRICS=['macro_f1','accuracy']


def verify(name):
    if name=='usc':
        d=pd.read_csv(P/'usc'/'files.csv').query('include==1').copy()
        d['placement']='same'
    else:
        d=pd.read_csv(P/'sampling'/'events.csv')
    k=d.class_id.nunique()
    tr=d.query("part=='dev'").reset_index(drop=True)
    te=pd.concat([tr,d.query("part=='test'")],ignore_index=True)
    source='utd' if name=='center' else name
    with np.load(O/(source+'_rows.npz')) as z:
        for key,ref in [('record',tr.record),('methods',ARMS),('seeds',SEEDS)]:
            np.testing.assert_array_equal(z[key],ref)
        plans=z['rows']
    checks=[]
    for f,rows in enumerate(plans):
        assert rows.shape==(4,42,k*18)
        # All original windows exactly once across the three turns of each block.
        block=np.sort(rows.reshape(4,14,-1),axis=-1)
        assert (np.diff(block,axis=2)>0).all() and (block==block[0]).all()
        held=te[te.fold==f]
        for r in range(42):
            w=rows[:,r]
            assert np.unique(w%3).size==3
            assert (w%3==np.arange(k*18)%3).all()
            v=w//3
            labels=tr.class_id.to_numpy()[v]
            who=tr.person.to_numpy()[v]
            trial=tr.trial.to_numpy()[v]
            side=(tr.placement.to_numpy()[v]=='wrist').astype(int)
            assert (labels==np.repeat(np.arange(k),18)).all()
            assert (trial==np.tile(np.repeat([1,2,3],6),k)).all()
            assert not np.isin(who,held.person).any()
            # Equality of the joint (actor, trial number, device location) distribution.
            key=who*10+trial*2+side
            assert (np.sort(key[1:],axis=1)==np.sort(key[1])).all()
            for i,method in enumerate(ARMS):
                pair=who[i]*k+labels[i]
                users,n=np.unique(who[i],return_counts=True)
                _,h=np.unique(pair,return_counts=True)
                each=[2,2,2,6][i]
                assert len(users)==(2 if i==0 else 6) and n.min()==n.max()
                assert len(h)==k*each and h.min()==h.max()==18//each
                assert np.all(np.unique(v[i],return_counts=True)[1]==3)
                pairs=np.unique(np.sort(who[i].reshape(k,18),axis=1),axis=0)
                if i==1: assert len(pairs)==3
                checks.append([name,f,r//3,SEEDS[r],method,len(users),n.min(),each,len(h),len(pairs),len(v[i]),held.person.nunique()])
    with np.load(O/(name+'_pred.npz')) as z:
        for key,ref in [('methods',ARMS),('seeds',SEEDS),('record',te.record),('person',te.person),('fold',te.fold)]:
            np.testing.assert_array_equal(z[key],ref)
        p=z['pred']
        assert p.shape==(4,42,len(te),3) and p.min()>=0 and p.max()<k
    return te,p,k,checks


def analyze(name,d,p,k,tables):
    rnd=np.random.default_rng(14443 if name=='usc' else 14444)
    n=d.person.nunique()
    w=rnd.multinomial(n,np.ones(n)/n,size=DRAWS)
    seed_w=np.repeat(rnd.multinomial(14,np.ones(14)/14,size=DRAWS)/42,3,axis=1)
    out={}
    for part,g in d.groupby('part'):
        truth=np.repeat(g.class_id.to_numpy(),3)
        assert g.person.nunique()==n
        vals=[]
        for method,a in zip(ARMS,p[:,:,g.index]):
            _,tp,den=counts(g,a,k)
            t=tp.sum(0)
            b=den.sum(0)
            estimate0=estimate(t,b)
            vals_class=200*t/np.maximum(b,1)
            indiv=estimate(tp,den)[:,:,1].mean(1)
            pred=a.reshape(len(SEEDS),-1)
            check=100*np.array([f1_score(truth,row,labels=np.arange(k),average=None,zero_division=0) for row in pred])
            np.testing.assert_allclose(vals_class,check,atol=1e-10)
            np.testing.assert_allclose(estimate0[:,1],100*(pred==truth).mean(1),atol=1e-10)
            tt=(w@tp.reshape(n,-1)).reshape(DRAWS,len(SEEDS),k)
            bb=(w@den.reshape(n,-1)).reshape(DRAWS,len(SEEDS),k)
            resampled=(estimate(tt,bb)*seed_w[:,:,None]).sum(axis=1)
            vals.append((estimate0,resampled,indiv,vals_class.mean(0)))
            tables['scores'].append([name,part,method,n,len(g),k,*estimate0.mean(0),*estimate0.std(0,ddof=1)])
        for comp,(l,r) in PAIRS.items():
            shift,dist,users,classes=[x-y for x,y in zip(vals[l],vals[r])]
            out[name,part,comp]=(shift,dist)
            for j,c in enumerate(classes): tables['classes'].append([name,part,comp,j,c])
            for u,hit in zip(np.unique(g.person),users): tables['people'].append([name,part,comp,u,hit])
            for seed,x in zip(SEEDS,shift): tables['seed_effects'].append([name,part,comp,seed,*x])
    return out


def main():
    fields={'audit':'source fold rotation seed method users windows_per_user users_per_class pairs actor_sets windows test_people',
            'scores':'source part method people records classes macro_f1 accuracy sd_f1 sd_accuracy',
            'people':'source part comparison person accuracy_change',
            'classes':'source part comparison class_id f1_change',
            'seed_effects':'source part comparison seed macro_f1 accuracy',
            'effects':'source part comparison metric change lo hi family_lo family_hi positive_seeds negative_seeds positive_blocks negative_blocks drop_min drop_max'}
    tables={name:[] for name in fields}
    results={}
    for name in ['usc','utd','center']:
        d,p,k,checks=verify(name)
        tables['audit'].extend(checks)
        results.update(analyze(name,d,p,k,tables))
    primary=[key for key in results if key[0] in ('usc','utd') and key[1]=='test']
    diffs=np.stack([np.abs(results[key][1]-results[key][0].mean(0)) for key in primary],1)
    assert diffs.shape==(DRAWS,6,2)
    margin=np.quantile(diffs.max(axis=(1,2)),.95)
    for key,(pt,sim) in results.items():
        q=margin if key in primary else np.nan
        lo,hi=np.quantile(sim,[.025,.975],axis=0)
        group=pt.reshape(14,3,2).mean(1)
        omit=(group.sum(0)-group)/13
        for j,m in enumerate(METRICS):
            delta=pt[:,j].mean()
            tables['effects'].append([*key,m,delta,lo[j],hi[j],delta-q,delta+q,
                (pt[:,j]>1e-10).sum(),(pt[:,j]<-1e-10).sum(),(group[:,j]>1e-10).sum(),(group[:,j]<-1e-10).sum(),
                omit[:,j].min(),omit[:,j].max()])
    for name,cols in fields.items():
        a=pd.DataFrame(tables[name],columns=cols.split())
        a.to_csv(O/(name+'.csv'),index=False,float_format='%.10g')
        if name=='effects': print(a.query("part=='test'").round(3).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(1): main()
