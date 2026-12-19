"""Reconstruct inner choices and scores directly from participant IDs and saved labels."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

R=Path(__file__).resolve().parent
P=R.parent
def read(name):
    return pd.read_csv(R/(name+'.csv'))

def metrics(y,p):
    assert p.shape[1]==len(y) and p.min()>=0 and p.max()<15
    f=[100*f1_score(y,row,average='macro',labels=np.arange(15),zero_division=0) for row in p]
    return np.column_stack([f,(p==y).mean(1)*100])

def check():
    d=pd.read_csv(P.parent/'partial_choice_20261212'/'records.csv').query("part=='dev'")
    t=[pd.read_csv(P/f) for f in ('fresh.csv','followup/test.csv')]
    people=read('people').set_index('person')
    assert len(people)==60 and people.index.is_unique
    choices=read('chosen').set_index(['training','outer'])
    inner=read('inner').set_index(['training','outer','candidate'])
    scores=read('scores').set_index(['wave','split','model'])
    valid=[]
    with np.load(R/'inner.npz') as a,np.load(R/'predictions.npz') as b:
        for key,ref in [('seeds',np.arange(7201,7231)),('first',t[0].record),('second',t[1].record),
                        ('panels',np.arange(9201,9205))]:
            np.testing.assert_array_equal(b[key],ref)
        np.testing.assert_array_equal(a['seeds'],np.arange(7101,7113))
        models=b['models'].tolist()
        pred=b['pred']
        for split,table in zip(b['panels'],pred):
            s=str(split)
            key='rotation'+s
            for _,group in people.groupby('platform'):
                np.testing.assert_array_equal(np.sort(group.official),np.sort(group[s]))
            hold=np.repeat(d.person.map(people[s]).to_numpy(),3)
            y=np.repeat(d.class_id.to_numpy(),3)
            trerr=[]; policies=[]
            for f in range(5):
                m=hold!=f
                estimates=[]
                for candidate in models[:4]:
                    q=a[f'{key}_{f}_{candidate}']
                    assert (q[:,~m]==-1).all()
                    z=metrics(y[m],q[:,m]).mean(0)
                    estimates.append(z)
                    record=inner.loc[(key,f,candidate)]
                    assert m.sum()==3*record.records
                    trerr.append(max(abs(z-[record.macro_f1,record.accuracy])))
                z=np.array(estimates)
                top=int(z[:,0].argmax())
                guard=int(np.where(z[:,1]>=z[0,1],z[:,0],-np.inf).argmax())
                assert [models[top],models[guard]]==choices.loc[(key,f),['selected','guard']].tolist()
                policies.append([top,guard])
            for i,dest in enumerate(t):
                xx=table[:,:,:len(t[0])] if i==0 else table[:,:,len(t[0]):]
                p=dict(zip(models,xx))
                idx=dest.person.map(people[s]).to_numpy()
                for j,name in enumerate(['tuned','guard']):
                    p[name]=np.stack([xx[policies[f][j],:,u] for u,f in enumerate(idx)],axis=1)
                err=[]
                for name,values in p.items():
                    row=scores.loc[(i+1,s,name)]
                    point=metrics(np.repeat(dest.class_id.to_numpy(),3),values.reshape(30,-1)).mean(0)
                    err.append(max(abs(point-[row.macro_f1,row.accuracy])))
                valid.append([split,i+1,len(trerr),len(err),max(trerr),max(err)])
    df=pd.DataFrame(valid,columns='split wave inner_models outer_models max_inner_diff max_outer_diff'.split())
    assert df.iloc[:,-2:].to_numpy().max()<1e-7
    df.to_csv(R/'verified.csv',index=False)
    print(df.to_string(index=False))

if __name__=='__main__':
    check()
