from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import Nystroem
from threadpoolctl import threadpool_limits
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np,pandas as pd
from scores import metrics,metric_names
from students import fit,M
from pair_scores import splice
P=Path(__file__).parent
def job(arg):
    h,m,arch=arg
    tr=u!=h
    it=np.repeat(tr,2)
    X=feats[m].reshape(-1,32).astype(float)
    std=StandardScaler().fit(X[it]);x=std.transform(X[it]);z=std.transform(X[~it])
    if arch=='rbf':
        ker=Nystroem(kernel='rbf',gamma=1/32,n_components=128,random_state=23)
        x=ker.fit_transform(x);z=ker.transform(z)
    x,z=[np.column_stack([j,np.ones(len(j))]) for j in (x,z)]
    hard=np.eye(12)[y[tr].repeat(2)]
    r={}
    def add(source,conf,rest,p,temp=1,hard0=hard):
        if p is not None:assert np.allclose(p.sum(1),1) and p.min()>=0
        k='|'.join([arch,M[m],source,conf,rest,str(temp)])
        r[k]=fit(x,z,hard0,p,temp)
    add('hard','-','-',None)
    add('ls','-','-',None,hard0=.9*hard+.1/12)
    for g,source in enumerate(['acc','wide']):
        qs=[target[h,i,g,tr].reshape(-1,12).astype('float64') for i in (0,1)]
        for q in qs:q/=q.sum(1,keepdims=True)
        for i,q in enumerate(qs):
            other=qs[1-i]
            add(source,M[i],M[i],q)
            add(source,M[i],M[i],q,2)
            add(source,M[i],M[1-i],splice(q,other,hard))
            add(source,M[i],'uniform',splice(q,np.ones_like(q),hard))
            pc=(q*hard).sum(1).mean()
            add(source,M[i]+'_mean','uniform',pc*hard+(1-pc)*(1-hard)/11)
    return h,r
def evaluate_predictions():
    a=np.load(P/'natural_targets.npz');b=np.load(P/'natural_predictions.npz')
    users=a['u'];y0=a['y']
    p=a['p']; rows=[]
    ind=a['individual']
    for h in range(14):
        for g,src in enumerate(['acc','wide']):
            for m in range(2):
                train=users!=h
                train_scores=metrics(y0[train].repeat(2),p[h,m,g,train].reshape(-1,12))
                hold=metrics(y0[~train].repeat(2),p[h,m,g,~train].reshape(-1,12))
                raw=ind[m,g][:,~train]
                assert np.allclose(raw.mean(0),p[h,m,g,~train],atol=1e-6)
                separate=np.mean([metrics(y0[~train].repeat(2),q.reshape(-1,12)) for q in raw],axis=0)
                rows.append([src,M[m],h+1,*train_scores,*hold,*separate])
    main=pd.DataFrame(rows,columns=['source','teacher','person']+[i+j for i in ['train_','test_','separate_'] for j in metric_names])
    main.to_csv(P/'natural_teacher_folds.csv',index=False)
    r=main.drop(columns='person').groupby(['source','teacher']).mean()
    r.to_csv(P/'natural_teacher.csv')
    print(r[['train_f1','test_f1','separate_f1','test_nll']].round(4).to_string())
    rows=[];idx='student pre source conf rest temp'.split()
    for key,pred in zip(b['names'],b['p']):
        for h in range(15):
            sel=(users==h).repeat(2) if h<14 else np.ones(990,dtype=bool)
            rows.append(key.split('|')+[h+1 if h<14 else 0,*metrics(y0.repeat(2)[sel],pred[sel])])
    df=pd.DataFrame(rows,columns=idx+['person']+metric_names)
    df.to_csv(P/'natural_student_folds.csv',index=False)
    e=df.query('person>0').groupby(idx)[metric_names].mean()
    e.join(df.query('person==0').set_index(idx)[metric_names].add_prefix('pooled_')).to_csv(P/'natural_student.csv')
    print(e.reset_index().query("source=='wide' and conf==rest").pivot(index=['student','pre','temp'],columns='conf',values='f1').round(4))
if __name__=='__main__':
    dd=np.load(P/'natural_targets.npz')
    feats,u,y,target=(dd[k] for k in ['features','u','y','p'])
    allp={}
    with threadpool_limits(limits=1),ProcessPoolExecutor(max_workers=7,mp_context=mp.get_context('fork')) as pool:
        for i,(h,r) in enumerate(pool.map(job,[(h,m,k) for h in range(14) for m in range(2) for k in ('linear','rbf')])):
            for key,val in r.items():
                if key not in allp: allp[key]=np.full((990,12),np.nan)
                allp[key][np.repeat(u==h,2)]=val
            if i%4==3:print('natural students',h+1,flush=True)
    data=np.stack(list(allp.values()))
    assert np.isfinite(data).all() and np.allclose(data.sum(-1),1)
    np.savez_compressed(P/'natural_predictions.npz',p=data.astype('float32'),names=list(allp))
    evaluate_predictions()

