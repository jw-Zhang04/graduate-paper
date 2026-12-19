"""Audit actual participant IDs and window multiplicity, then score saved hard predictions."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

B=Path(__file__).resolve().parent
P=B.parent
sys.path.insert(0,str(P))
from paired import analyze

SEEDS=np.arange(9301,9331)
ACTIONS=list('ABCDE')
EXTRA=pd.read_csv(P.parent/'partial_choice_20261212'/'records.csv').query("part=='dev'")
FEW=np.flatnonzero(EXTRA.groupby('class_id').person.nunique().to_numpy()<=7)
PAIRS={'people':('B','A'),'recordings':('C','B'),'vs_random':('C','D'),'all_vs_C':('E','C')}
PRIMARY=['people','recordings','vs_random']


def targets(name):
    if name=='extra':
        dev=pd.concat([EXTRA,pd.read_csv(P/'archive.csv')],ignore_index=True)
        return dev,{'pool':dev,'first':pd.read_csv(P/'fresh.csv'),'second':pd.read_csv(P/'followup'/'test.csv')},15
    if name=='usc': d=pd.read_csv(P/'usc'/'files.csv').query('include==1').copy()
    else: d=pd.read_csv(P/'sampling'/'events.csv')
    d['label']=d.class_id.astype(str)
    return d[d.part=='dev'],{name:d[d.part=='test']},(12 if name=='usc' else 27)


def unique(a):
    return 1+(np.diff(np.sort(a,axis=-1),axis=-1)>0).sum(-1)


def inputs(name,support):
    d,parts,k=targets(name)
    t=pd.concat(parts.values(),ignore_index=True)
    with np.load(B/(name+'_pred.npz')) as z:
        for key,ref in [('record',t.record),('fold',t.fold),('person',t.person),('seeds',SEEDS),('methods',ACTIONS)]:
            np.testing.assert_array_equal(z[key],ref)
        pred=z['pred']
        assert pred.shape==(5,30,len(t),3) and pred.min()>=0 and pred.max()<k
    filename='utd' if name=='center' else name
    with np.load(B/(filename+'_rows.npz')) as z:
        np.testing.assert_array_equal(z['seeds'],SEEDS)
        for f in sorted(t.fold.unique()):
            people=t.loc[t.fold==f,'person']
            a=z[f'E_{f}']
            assert (a.reshape(10,3,-1)==a[::3,None]).all()
            available=np.sort(a[::3],axis=1)
            assert np.all(np.diff(available,axis=1)>0)
            for policy,persons,records in zip(ACTIONS,[1,3,3,0,3],[3,3,9,0,9]):
                block=z[f'{policy}_{f}']
                if policy!='E':
                    np.testing.assert_array_equal(np.sort(block.reshape(10,-1),axis=1),available)
                y=block.reshape(30,-1,27 if policy=='E' else 9)
                assert (y%3==np.arange(y.shape[-1])%3).all()
                rr=y//3
                pp=d.person.to_numpy()[rr]
                ll=d.class_id.to_numpy()[rr]
                assert not np.isin(pp,people).any()
                assert (ll==ll[:,:,:1]).all()
                assert (unique(ll[:,:,0])==k).all()
                if policy=='A': reference=ll[:,:,0]
                else: np.testing.assert_array_equal(ll[:,:,0],reference)
                if persons:
                    assert (unique(pp)==persons).all()
                    assert (unique(rr)==records).all()
                if policy=='B': who=pp
                if policy=='C': np.testing.assert_array_equal(who,pp)
                support.append([name,f,policy,len(np.unique(people)),rr.shape[1],block.shape[1],
                                unique(pp).mean(),unique(rr).mean()])
    start=0
    for tag,q in parts.items():
        yield tag,q.reset_index(drop=True),k,dict(zip(ACTIONS,pred[:,:,start:start+len(q)]))
        start+=len(q)


def main():
    support=[]; groups=[]; checks=[]
    for name in ('extra','usc','utd','center'):
        for tag,d,k,methods in inputs(name,support):
            scores,effects=analyze(B,tag,d,k,methods,PAIRS,primary=PRIMARY,stratified=(name=='extra'),seed_ids=SEEDS)
            for r in scores.itertuples():
                p=methods[r.model].reshape(len(SEEDS),-1)
                y=np.repeat(d.class_id.to_numpy(),3)
                per_class=100*np.array([f1_score(y,row,average=None,labels=np.arange(k),zero_division=0) for row in p])
                err=max(abs(per_class.mean()-r.macro_f1),abs(100*(y==p).mean()-r.accuracy))
                assert err<1e-9
                checks.append([tag,r.model,len(d),d.person.nunique(),err])
                if name=='extra':
                    for level,columns in [('2-7',FEW),('13-39',np.setdiff1d(np.arange(k),FEW))]:
                        m=d.class_id.isin(columns)
                        hit=(p[:,np.repeat(m,3)]==y[np.repeat(m,3)])
                        groups.append([tag,r.model,level,len(columns),int(m.sum()),d[m].person.nunique(),
                                       per_class[:,columns].mean(),hit.mean()*100])
            print(tag, 'mean F1/accuracy',scores[['macro_f1','accuracy']].round(2).to_numpy().tolist())
            print(effects[['comparison','metric','change','family_lo','family_hi']].round(3).to_string(index=False))
    for key,rows,cols in [('bands',groups,'sample model dev_people classes records people mean_f1 accuracy'),
            ('checked',checks,'sample model records people max_abs_difference'),
            ('coverage',support,'sample fold model test_people groups windows people_per_group records_per_group')]:
        pd.DataFrame(rows,columns=cols.split()).to_csv(B/(key+'.csv'),index=False,float_format='%.10g')


if __name__=='__main__':
    with threadpool_limits(limits=1): main()
