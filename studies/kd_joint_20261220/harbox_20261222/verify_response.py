"""Recompute the primary training response from final weights and the original teacher outputs."""
from time import perf_counter
import numpy as np
import pandas as pd
from fit_harbox import (OUT, FOLDS, SEEDS, PANELS, K, torch, setup, ce, streams,
                         dataset, Student, predict, cell)
from design import balanced


def replay(d,x,h,seed,ref,adversaries):
    path=cell('outer',(h,),seed)
    train=d[d.fold!=h]
    people,person=np.unique(train.person,return_inverse=True)
    fold=train.groupby('person').fold.first().loc[people].to_numpy()
    reshuffle=np.empty((23,len(people)),int)
    for v in np.unique(fold):
        block=np.flatnonzero(fold==v)
        order=balanced(23,23,h,v,seed)
        reshuffle[:,block]=block[order]
    np.testing.assert_array_equal(fold[reshuffle],np.tile(fold,(23,1)))
    assert (np.sort(reshuffle,axis=1)==np.arange(len(people))).all()
    for i in range(len(people)):
        np.testing.assert_array_equal(np.sort(reshuffle[:,i]), np.flatnonzero(fold==fold[i]))
    weights=torch.load(path.with_suffix('.pt'),map_location='cpu',weights_only=True)
    znet=Student('motion',K).cuda()
    _,items,_=streams(x[d.fold.to_numpy()!=h],h,seed,600,K)
    ids=items[0].flatten().cpu().numpy()
    views=items[1].flatten(0,1)
    test=x[d.fold.to_numpy()==h].cuda()
    raw_group=person*K+train.y.to_numpy()
    n=np.bincount(ids)[:,None]
    m=np.bincount(raw_group)[:,None]
    assert n.min()>0 and m.min()>=1

    # Form each group mean by two explicit averages, first by original window, then by activity.
    def avg(rows):
        by_window=np.zeros((len(train),K))
        np.add.at(by_window,ids,rows)
        by_group=np.zeros((len(people)*K,K))
        np.add.at(by_group,raw_group,by_window/n)
        return (by_group/m).reshape(len(people),K,K)

    with np.load(path.with_suffix('.input.npz')) as f, np.load(path.with_suffix('.npz')) as stored:
        np.testing.assert_array_equal(ids,f['ids'][:len(ids)])
        for panel in PANELS:
            def mean_scores(label):
                name=panel+label+('50' if label in ('E','P') else '')
                znet.load_state_dict(weights[name])
                np.testing.assert_array_equal(predict(znet,test),stored[name+'_600'])
                return avg(predict(znet,views))

            e=avg(f[panel][:len(ids)])
            e[:,np.arange(K),np.arange(K)]=0.
            shift=np.zeros_like(e)
            for v in np.unique(fold):
                mask=fold==v
                a=e[mask]
                share=a.sum(0)
                base=a.sum(2,keepdims=True)*share/share.sum(1,keepdims=True)
                shift[mask]=a-base
            primary=shift.copy()
            for v in np.unique(fold):
                mask=fold==v
                base=e[mask]-shift[mask]
                for y in range(K):
                    worst=shift[mask,y].min(0)
                    take=worst<0
                    scale=min(1.,.99*np.min(base[:,y].min(0)[take]/-worst[take])) if take.any() else 1.
                    primary[mask,y]*=scale

            stats=ref.loc[panel,h,seed]
            baseline=mean_scores('P')
            check=[]
            def endpoint(name,b):
                delta=mean_scores(name)-baseline
                measure=(b*delta).sum(2).mean(1)
                check.append(abs(measure.mean()-stats.loc[name,'net_B']))
                return measure,delta

            endpoint('E',shift)
            observed,real=endpoint('V',primary)
            changes=[endpoint('R'+str(j),primary[where]) for j,where in enumerate(reshuffle)]
            scrambled=np.mean([x[0] for x in changes],axis=0)
            centered=(primary*(real-np.mean([x[1] for x in changes],axis=0))).sum(2).mean(1)
            check.append(abs(centered.mean()-stats.loc['V','centered']))
            row=adversaries.loc[panel,h,seed]
            if row.moved>0:
                idx=np.searchsorted(people,np.fromstring(row.donor,dtype=int,sep=' '))
                np.testing.assert_array_equal(np.sort(idx),np.arange(len(people)))
                np.testing.assert_array_equal(fold[idx],fold)
                endpoint('X',primary[idx])
            assert max(check)<1e-6
            yield pd.DataFrame(dict(panel=panel,h=h,seed=seed,person=people,
                V=observed,R=scrambled,difference=observed-scrambled,centered=centered,
                raw_energy=(shift**2).sum((1,2)),kept_energy=(primary**2).sum((1,2)),
                max_error=max(check),checked=len(check)))


if __name__=='__main__':
    setup()
    d,six=dataset()
    x=torch.from_numpy(ce.worker_args(d.assign(**{'eval':False}),six,{})[0])
    ref=pd.read_csv(OUT/'response.csv').set_index(['panel','h','seed','arm']).sort_index()
    adversaries=pd.read_csv(OUT/'opponents.csv').set_index(['panel','h','seed'])
    rows=[]
    started=perf_counter()
    for h in FOLDS:
        for s in SEEDS:
            rows.extend(replay(d,x,h,s,ref,adversaries))
            print('verified',h,s,round(perf_counter()-started,1),flush=True)
    data=pd.concat(rows,ignore_index=True)
    assert len(data)==2*24*69 and data.groupby(['panel','person']).size().eq(18).all()
    data.to_csv(OUT/'response_by_person.csv.gz',index=False)
    print('B and centered maximum error',data.max_error.max())
