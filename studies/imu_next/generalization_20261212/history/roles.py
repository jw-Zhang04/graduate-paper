"""Compare each target's old/new activity pair and its original held-out-person predictions."""
from pathlib import Path
import numpy as np
import pandas as pd

Q=Path(__file__).resolve().parent
P=Q.parent
B=P/'balance'
MODEL=['leaf1','linear']
ROLES=['seen','new','unseen']
ARMS=['mixed_pairs','all_six']


def load(name):
    if name=='usc':
        d=pd.read_csv(P/'usc'/'files.csv').query('include==1')
        old='usc'
    else:
        d=pd.read_csv(P/'sampling'/'events.csv')
        old='center'
    train=d[d.part=='dev'].reset_index(drop=True)
    test=d[d.part=='test'].reset_index(drop=True)
    assert train.trial.max()==3 and test.trial.min()==4
    assert not set(train.record)&set(test.record)
    with np.load(B/(name+'_rows.npz')) as z:
        np.testing.assert_array_equal(z['record'],train.record)
        np.testing.assert_array_equal(z['methods'][2:],ARMS)
        idx=z['rows'][:,2:]
    assert (idx%3==np.arange(idx.shape[-1])%3).all()
    rows=idx[:,:,:,::3]//3
    assert np.all(idx//3==np.repeat(rows,3,axis=3))
    assert (np.diff(np.sort(rows,axis=-1),axis=-1)>0).all()
    k=train.class_id.nunique()
    assert (train.class_id.to_numpy()[rows]==np.repeat(np.arange(k),6)).all()
    providers=train.person.to_numpy()[rows].reshape(len(rows),2,42,k,6)
    with np.load(Q/(name+'_pred.npz')) as z:
        np.testing.assert_array_equal(z['record'],test.record)
        np.testing.assert_array_equal(z['person'],test.person)
        np.testing.assert_array_equal(z['seeds'],np.arange(9401,9443))
        np.testing.assert_array_equal(z['method'],MODEL)
        np.testing.assert_array_equal(z['allocations'],ARMS)
        p=z['pred']
    assert p.shape==(2,2,len(rows),42,len(test),3) and p.min()>=0 and p.max()<k
    with np.load(B/(old+'_pred.npz')) as z:
        np.testing.assert_array_equal(z['record'][len(train):],test.record)
        held=z['pred'][2:,:,len(train):]
    for f in range(len(rows)):
        mask=test.fold.to_numpy()==f
        assert not np.isin(providers[f],test.person[mask]).any()
        np.testing.assert_array_equal(p[0,:,f][:,:,mask],held[:,:,mask])
    return test,providers,p


def member(test,providers,p,u):
    f=test.fold[test.person==u].unique()
    assert len(f)==1
    fold=f[0]
    mask=test.person.to_numpy()==u
    y=test.class_id.to_numpy()[mask]
    got=p[:,:,:,:,mask,:]
    correct=(got==y[None,:,None])
    exposure=(providers==u).sum(axis=-1)
    sparse=exposure[:,0]
    wide=exposure[:,1]
    assert np.isin(sparse,[0,3]).all() and np.isin(wide,[0,1]).all()
    assert (wide==wide[:,:,:1]).all() and (sparse.sum(2)==wide.sum(2)).all()
    assert not wide[fold].any()
    in_set=sparse==3
    seen=in_set[:,:,y]
    new=(wide[:,:,y]==1)&~seen
    outsider=np.broadcast_to((np.arange(len(providers))==fold)[:,None,None],seen.shape)
    assert not np.any(outsider&(seen|new))
    s=seen.reshape(len(providers),14,3,len(y)).sum(2)
    n=new.reshape(len(providers),14,3,len(y)).sum(2)
    assert (s<=1).all() and (n==2*s).all() and (s==s[:,:,:1]).all()
    freq=np.stack([seen,new,outsider])
    roles=freq[:,:,:,:,None]
    # Cumulative counts and their complements by complete three-seed rotation.
    correct_count=np.einsum('dfsij,rfsij->drs',correct.astype(float).reshape(4,len(providers),42,len(y),3),
                              np.broadcast_to(roles,roles.shape[:-1]+(3,)).astype(float),optimize=True)
    total=(freq.sum(axis=(1,3))*3)
    hits=correct_count.reshape(2,2,3,14,3).sum(-1)
    cases=total.reshape(3,14,3).sum(-1)
    assert (cases[0]*2==cases[1]).all() and (cases[2]==len(y)*9).all()
    # Every target has the same number of eligible models per role, including each deletion.
    assert (freq.sum(axis=(1,2))==freq.sum(axis=(1,2))[:,:1]).all()
    ratio=100*hits.sum(-1)/cases.sum(-1)
    without=100*(hits.sum(-1,keepdims=True)-hits)/(cases.sum(-1,keepdims=True)-cases)
    assert np.isfinite(without).all()
    decision=in_set[np.arange(len(providers))[None,None,:,None,None,None],
                    np.arange(42)[None,None,None,:,None,None],got]
    wrong=~correct&new[None,None,:,:,:,None]
    errors=wrong.sum(axis=(2,3,4,5))
    used=(wrong&decision).sum(axis=(2,3,4,5))
    assert (errors>0).all() and (used<=errors).all()
    role_correct=np.einsum('abfsij,rfsi->abri',correct.astype(np.float64),freq,optimize=True)
    per_record=100*role_correct/(3*freq.sum((1,2)))[None,None,:,:]
    np.testing.assert_allclose(per_record.mean(-1),ratio,atol=1e-10)
    return ratio,without,cases.sum(-1),errors,used,per_record


def changes(x):
    v=x[:,1]-x[:,0]
    return np.concatenate([v,(v[:,1]-v[:,0])[:,None]],axis=1)


def run(name,tables):
    test,providers,p=load(name)
    people=np.unique(providers)
    assert len(people)==(11 if name=='usc' else 8)
    allmeans=[];dropped=[];bias=[]
    for u in people:
        mean,omit,cases,errors,used,details=member(test,providers,p,u)
        n=int((test.person==u).sum())
        allmeans.append(mean)
        dropped.append(omit)
        bias.append(100*used/errors)
        for m,model in enumerate(MODEL):
            for j,role in enumerate(ROLES):
                tables['people'].append([name,model,u,role,n,3*n,int(cases[j]),*mean[m,:,j],
                                         mean[m,1,j]-mean[m,0,j]])
                for i,a in enumerate(test[test.person==u].itertuples()):
                    points=details[m,:,j,i]
                    tables['records'].append([name,model,u,a.record,a.class_id,a.trial,role,
                                              *points,points[1]-points[0]])
            for j,method in enumerate(ARMS):
                tables['errors'].append([name,model,u,method,int(errors[m,j]),int(used[m,j]),
                                         100*used[m,j]/errors[m,j],int(cases[1]),100*used[m,j]/cases[1]])
    bias=np.stack(bias)
    q=np.stack(allmeans)
    # N x method x arm x role -> method x role x N
    diff=changes(q.transpose(1,2,3,0))
    overall=diff.mean(-1)
    omits=changes(np.stack(dropped).mean(0))
    rng=np.random.default_rng(14467 if name=='usc' else 14468)
    w=rng.multinomial(len(q),np.ones(len(q))/len(q),2000)/len(q)
    boot=diff@w.T
    for m,model in enumerate(MODEL):
        for j,role in enumerate(ROLES):
            tables['scores'].append([name,model,role,len(people),int(test.person.isin(people).sum()),
                                     *q[:,m,:,j].mean(0)])
        tables['directions'].append([name,model,*bias[:,m].mean(0),np.mean(bias[:,m,1]-bias[:,m,0])])
    return overall,boot,omits,diff


def main():
    fields={'people':'source model person role records test_windows prediction_count concentrated broad change',
            'records':'source model person record class_id trial role concentrated broad change',
            'errors':'source model person method errors trained_class_errors percent new_predictions percent_all',
            'scores':'source model role people records concentrated broad',
            'directions':'source model concentrated_error_pct broad_error_pct change',
            'effects':'source model contrast change lo hi simultaneous_lo simultaneous_hi positive negative omit_min omit_max'}
    tables={key:[] for key in fields}
    results={n:run(n,tables) for n in ['usc','utd']}
    shifts=np.concatenate([np.abs(sim[0]-v[0,:,None]) for v,sim,_,_ in results.values()])
    assert shifts.shape==(8,2000)
    q=np.quantile(shifts.max(0),.95)
    for name,(v,boot,omit,people) in results.items():
        for i,model in enumerate(MODEL):
            for j,key in enumerate(ROLES+['new_minus_seen']):
                point=v[i,j]
                lo,hi=np.quantile(boot[i,j],[.025,.975])
                radius=q if i==0 else np.nan
                tables['effects'].append([name,model,key,point,lo,hi,point-radius,point+radius,
                                         (people[i,j]>1e-10).sum(),(people[i,j]<-1e-10).sum(),
                                         omit[i,j].min(),omit[i,j].max()])
    for tag,cols in fields.items():
        df=pd.DataFrame(tables[tag],columns=cols.split())
        df.to_csv(Q/(tag+'.csv'),index=False,float_format='%.10g')
        if tag in ['scores','effects','directions']: print(df.round(3).to_string(index=False))


if __name__=='__main__': main()
