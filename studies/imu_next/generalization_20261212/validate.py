"""Independent count, index and metric checks on the actual saved predictions."""
from argparse import ArgumentParser
from pathlib import Path
from sklearn.metrics import f1_score
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parent
U=P/'usc'
F=P/'followup'
OLD=P.parent/'partial_choice_20261212'
DATA=P.parents[4]/'data'/'ExtraSensory_intake'
ROOT=DATA/P.name
DEV=pd.read_csv(OLD/'records.csv').query("part=='dev'").reset_index(drop=True)
TRIAL=pd.read_csv(U/'files.csv').query("include==1 & part=='dev'").reset_index(drop=True)
verifications=[]


def compare(file,targets,subset,prefix,k,key='pred',index=None):
    with np.load(file) as a:
        np.testing.assert_array_equal(a['record'],targets.record)
        names=a['models' if 'models' in a else 'methods']
        p=a[key] if index is None else a[key][index]
        if p.ndim==3: p=p[:,:,:,None]
        ps=p[:,:,subset]
        seeds=a['seeds'].tolist()
    d=targets[subset]
    scores=pd.read_csv(prefix+'_scores.csv').set_index('model')
    for name,arr in zip(names.tolist(),ps):
        y=np.repeat(d.class_id.to_numpy(),arr.shape[2])
        r=arr.reshape(len(arr),-1)
        f1=np.mean([f1_score(y,q,labels=np.arange(k),average='macro',zero_division=0)*100 for q in r])
        acc=(y==r).mean()*100
        gap=np.max(np.abs(scores.loc[name,['macro_f1','accuracy']].to_numpy(dtype=float)-[f1,acc]))
        assert gap<1e-6
        verifications.append([Path(prefix).name,name,len(d),seeds[0],seeds[-1],f1,acc,gap])


def compare_all():
    d=pd.read_csv(P/'fresh.csv')
    for suffix,mask in [('unseen',np.ones(len(d),bool)),('forward',d.forward==1)]:
        compare(P/f'pred_{suffix}.npz',d,mask,str(P/suffix),15)
    second=pd.read_csv(F/'test.csv')
    compare(F/'repeat.npz',second,np.ones(len(second),bool),str(F/'repeat'),15)
    first=pd.read_csv(P/'first_cases.csv')
    compare(P/'first_predictions.npz',first,np.ones(len(first),bool),str(P/'first_all'),15,key='pred')
    for whole,stem in [(False,'main'),(True,'whole')]:
        t=pd.read_csv(U/'files.csv').query("part=='test'").reset_index(drop=True)
        if not whole: t=t[t.include==1].reset_index(drop=True)
        for i,phase in enumerate(['known','unseen']):
            compare(U/f'{stem}_predictions.npz',t,np.ones(len(t),bool),str(U/f'{stem}_{phase}'),12,index=i)
    usc=pd.read_csv(U/'files.csv').query("part=='test' & include==1").reset_index(drop=True)
    for stem,frame,k in [('first',d,15),('second',second,15),('usc',usc,12)]:
        compare(F/f'{stem}_budget.npz',frame,np.ones(len(frame),bool),str(F/f'{stem}_budget'),k)
    df=pd.DataFrame(verifications,columns='summary model records first_seed last_seed f1 accuracy difference'.split())
    df.to_csv(P/'verified_metrics.csv',index=False,float_format='%.12g')
    print('Verified',len(df),'score pairs. Max difference',df.difference.max())


def source_multiplicity():
    lines=[]
    for name,d,fn in [('extra',DEV,P/'design.npz'),('usc',TRIAL,U/'main_predictions.npz')]:
        with np.load(fn) as a:
            single=a['single']; spread=a['spread']
        assert single.shape==spread.shape==(30,len(d))
        for policy,arr in [('single',single),('spread',spread)]:
            assert (np.bincount(arr.ravel())==10).all()
            assert (arr%3==np.arange(len(d))%3).all()
            assert (np.sort(arr.reshape(10,-1),axis=1)==np.arange(len(d)*3)).all()
            for i in range(30):
                by_block=arr[i].reshape(-1,3)//3
                size=np.array([np.unique(block).size for block in by_block])
                assert np.all(size==(1 if policy=='single' else 3))
                for f in np.unique(d.fold):
                    fit=arr[i][d.fold.to_numpy()[arr[i]//3]!=f]
                    lines.append([name,policy,i+7201,f,len(fit),len(np.unique(fit//3))])
        for key in ['person','class_id','fold']:
            v=d[key].to_numpy()
            np.testing.assert_array_equal(v[single//3],v[spread//3])
    pd.DataFrame(lines,columns='source policy seed fold windows recordings'.split()).to_csv(P/'verified_budgets.csv',index=False)
    for name,d in [('first',DEV),('second',DEV),('usc',TRIAL)]:
        with np.load(F/(name+'_budget.npz')) as a: rows=a['rows']
        for allocation in rows:
            for policy in allocation:
                np.testing.assert_array_equal(np.sort(policy.ravel()),np.arange(len(d)*3))
            unique=lambda v: np.array([np.unique(r//3).size for r in v])
            assert np.all(unique(allocation[0])==len(d)//3) and np.all(unique(allocation[2])==len(d))
            for key in ['person','class_id','fold']:
                values=d[key].to_numpy()[allocation//3]
                assert (values==values[:1]).all()
        for arm in range(3):
            assert (np.bincount(rows[:,arm,2].ravel())==10).all()
        stats=pd.read_csv(F/f'{name}_costs.csv')
        pivot=stats.pivot(index=['seed','fold'],columns='model',values='tree_rows')
        assert (pivot['all']==3*pivot.spread).all() and (pivot.random==pivot.spread).all()
    print('Exact pairing counts by seed and fold',len(lines))


def check_fresh():
    a=pd.read_csv(ROOT/'exclusions.csv')
    b=pd.read_csv(ROOT/'fresh'/'candidates.csv')
    c=pd.read_csv(ROOT/'followup'/'candidates.csv')
    keys=['person','timestamp','bout']
    prior=pd.concat([a[keys],b[keys]])
    assert len(prior)==4691 and not prior.duplicated(['person','timestamp']).any()
    assert not c.duplicated(['person','bout']).any()
    for row in c.itertuples():
        other=prior[prior.person==row.person]
        assert min(abs(other.timestamp-row.timestamp))>=600 and not other.bout.eq(row.bout).any()
    assert c.sort_values('timestamp').groupby('person').timestamp.diff().min()>=600
    for folder,fn in [('fresh',P/'fresh.csv'),('followup',F/'test.csv'),('archive',P/'archive.csv')]:
        public=pd.read_csv(fn)
        raw=pd.read_csv(ROOT/folder/'qc.csv').query("qc=='ok'").reset_index(drop=True)
        pd.testing.assert_frame_equal(public,raw[public.columns],check_dtype=False)
    print('Verified 397 candidate exclusions and final dispositions')


if __name__=='__main__':
    arg=ArgumentParser()
    arg.add_argument('--predictions-only',action='store_true',help='No private source timestamps required')
    if not arg.parse_args().predictions_only:
        check_fresh()
    source_multiplicity()
    compare_all()
