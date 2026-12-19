"""Rebuild each delete-one experiment from the original and replacement predictions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

O=Path(__file__).resolve().parent
P=O.parent


def score(d,p,k):
    result=[]
    truth=np.repeat(d.class_id.to_numpy(),3)
    for pred in p:
        got=pred.reshape(42,-1)
        assert got.shape[1]==len(truth) and got.min()>=0 and got.max()<k
        f=np.array([f1_score(truth,y,labels=np.arange(k),average='macro',zero_division=0) for y in got])
        result.append([f.mean()*100,(got==truth).mean()*100])
    return np.subtract(result[1],result[0])


def analyze(name):
    if name=='usc':
        data=pd.read_csv(P/'usc'/'files.csv').query('include==1')
    else:
        data=pd.read_csv(P/'sampling'/'events.csv')
    d=data.query("part=='dev'").reset_index(drop=True)
    t=data.query("part=='test'").reset_index(drop=True)
    k=d.class_id.nunique()
    actor=d.person.to_numpy()
    with np.load(O/(name+'_rows.npz')) as z:
        plans=z['rows'][:,2:]
        np.testing.assert_array_equal(z['record'],d.record)
    with np.load(O/(name+'_pred.npz')) as z:
        np.testing.assert_array_equal(z['record'][len(d):],t.record)
        p=z['pred'][2:,:,len(d):]
    ops=pd.read_csv(O/(name+'_swaps.csv'))
    assert not ops.duplicated(['fold','rotation','removed']).any()
    with np.load(O/(name+'_swaps.npz')) as z:
        np.testing.assert_array_equal(z['ops'],ops)
        np.testing.assert_array_equal(z['record'],t.record)
        np.testing.assert_array_equal(z['methods'],['mixed_pairs','all_six'])
        pred=z['pred']
        rows=z['rows']
    result=[]
    ref=score(t,p,k)
    prev=pd.read_csv(O/'effects.csv').query("part=='test' and source==@name and comparison=='coverage'")
    np.testing.assert_allclose(prev.change,ref,atol=1e-8)
    for u in sorted(t.person.unique()):
        keep=t.person.to_numpy()!=u
        test=score(t[keep],p[:,:,keep],k)
        expected=np.any((actor[plans//3]==u).reshape(len(plans),2,14,-1),axis=(1,3))
        changed=p.copy()
        used=ops[ops.removed==u]
        for i,a in used.iterrows():
            f,r=int(a.fold),int(a.rotation)
            assert expected[f,r]
            expected[f,r]=False
            subset=slice(3*r,3*r+3)
            idx=plans[f,:,subset]
            old=actor[idx//3]
            current=rows[i]//3
            assert (rows[i]%3==idx%3).all() and np.all(d.fold.to_numpy()[current]!=f)
            assert (actor[current]==np.where(old==u,a.donor,old)).all()
            assert a.donor not in old and a.donor!=u
            for v in ['class_id','trial']:
                x=d[v].to_numpy()
                assert (x[current]==x[idx//3]).all()
            mask=t.fold.to_numpy()==f
            assert keep[mask].all() and int(mask.sum())==a.tests
            assert (pred[i,:,:,:a.tests]>=0).all() and (pred[i,:,:,a.tests:]==-1).all()
            changed[:,subset][:,:,mask]=pred[i,:,:,:a.tests]
        assert not expected.any()
        both=score(t[keep],changed[:,:,keep],k)
        result.append([name,u,int(keep.sum()),len(used),len(used)*6,*ref,*test,*both,*(both-test)])
    assert sum(row[3] for row in result)==len(ops)
    return result


if __name__=='__main__':
    cols=('source omitted test_records replaced_rotations fits original_f1 original_acc '
          'test_only_f1 test_only_acc full_f1 full_acc training_shift_f1 training_shift_acc')
    df=pd.DataFrame(analyze('usc')+analyze('utd'),columns=cols.split())
    df.to_csv(O/'deletion.csv',index=False,float_format='%.10g')
    print(df.groupby('source')[cols.split()[5:]].agg(['min','max']).round(3).T.to_string())
