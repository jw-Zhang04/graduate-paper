"""Signal-group SFixed targets adapted to 450-step pilot. No historical SFixed score is substituted."""
from train_controls import *
from inputs import teacher_features
from sklearn.ensemble import ExtraTreesClassifier
from scipy.special import logit,expit
# Recursive signal partition as in projection/boundary/matched/groups/partitions.py, only Signal is needed.
def divide(x,n):
    if len(n)==1:return np.arange(len(x))
    c=x-x.mean(0);v=np.linalg.eigh(c.T@c)[1][:,-1]
    if v[np.argmax(abs(v))]<0:v=-v
    ids=np.argsort(c@v,kind='stable');i=len(n)//2
    l,r=np.split(ids,[sum(n[:i])])
    return np.r_[l[divide(x[l],n[:i])],r[divide(x[r],n[i:])]]
def owners(t,feat,sub,ds):
    res=np.empty(len(t),int)
    for (h,y),ii in t.assign(oof=sub).groupby(['oof','y']).indices.items():
        people,counts=np.unique(t.person.values[ii],return_counts=True)
        a=feat[ii,:32].astype(float);a=(a-a.mean(0))/a.std(0).clip(1e-10)
        perm=np.random.default_rng([20261224,9,['AICOS','KU','MOT','WISDM'].index(ds),h,y,4]).permutation(len(counts))
        ind=divide(a,counts[perm]);res[ii[ind]]=np.repeat(people[perm],counts[perm])
    return res
def colsum(q,w,g):
    return np.stack([np.bincount(g,v*w) for v in q.T],1)
def project(q,center,g,y,w,B):
    k=q.shape[1];eye=np.eye(k)[y];r=q*(1-eye);err=r.sum(1)
    n=np.bincount(g,w)
    odds=logit(err)
    lo=np.full(len(n),-50.);hi=-lo
    for _ in range(52):
        b=(lo+hi)/2
        flag=np.bincount(g,w*expit(odds+b[g]))<n*2*B
        lo=np.where(flag,b,lo);hi=np.where(flag,hi,b)
    mass=.5*expit(odds+b[g])
    goal=colsum(B*center[y],w,g)
    # Iterative proportional fitting on non-label cells. Structural zeros are excluded.
    r=r/err[:,None]*mass[:,None]
    for it in range(500):
        cur=colsum(r,w,g)
        gap=np.max(abs(cur-goal)/n[:,None])
        if gap<1e-11:break
        r*=np.divide(goal,cur,out=np.ones_like(cur),where=cur>0)[g]
        r*=mass[:,None]/r.sum(1,keepdims=True)
    assert gap<1e-10
    z=r+eye*(1-mass[:,None])
    resid=np.max(abs(colsum(z-((1-B)*eye+B*center[y]),w,g)/n[:,None]))
    assert resid<1e-9
    return z,resid
def run_s(key):
    ds,h=key;k,t,u,a,ev,design=inputs(ds,h)
    B=.1*(1-1/k)
    d,x=get(ds);x=x[d.fold.values!=h]
    f=teacher_features(x);fr=teacher_features(x[:,::-1].copy())
    subjects=np.random.default_rng(36100).permutation(np.unique(t.person))
    sub=np.empty(len(t),int);responses={};out=[];logs=[]
    for ax in [3,6]:
        m=ax//3*32
        preds=np.empty((len(t),k));back=np.empty_like(preds)
        for i,hold in enumerate(np.array_split(subjects,3)):
            ix=t.person.isin(hold).values;sub[ix]=i
            forest=ExtraTreesClassifier(n_estimators=128,criterion='entropy',min_samples_leaf=5,max_features='sqrt',class_weight='balanced',random_state=7201,n_jobs=1)
            forest.fit(f[~ix,:m],t.y.values[~ix])
            preds[ix]=forest.predict_proba(f[ix,:m]);back[ix]=forest.predict_proba(fr[ix,:m])
        def temp(p):
            z=np.sqrt(np.maximum(p,1e-9));return z/z.sum(1,keepdims=True)
        q=temp(preds);qr=temp(back)
        err=np.abs(1-q[np.arange(len(t)),t.y]-design['err'+str(ax)]).max()
        assert err<2e-7,(ds,h,ax,err)
        responses[ax]=q
        tv=abs(q-qr).sum(1)/2
        logs.append([ds,h,ax,len(t),err,tv.mean(),tv.max(),np.sum(tv>1e-8),np.sum(preds.argmax(1)!=back.argmax(1)),np.max(abs(f[:,:m]-fr[:,:m]))])
    group=owners(t,f,sub,ds)
    for seed in SEEDS:
        ii,y,wt,xb=stream(t,a,h,seed,k)
        g=pd.DataFrame({'owner':group[ii],'y':y}).groupby(['owner','y']).ngroup().values
        for ax in [3,6]:
            arm='S'+str(ax)+'a'
            lab,gap=project(responses[ax][ii],design['P'+str(ax)],g,y,wt,B)
            out.append(train(ds,h,seed,k,xb,wt,ev,arm,lab)+[gap])
    print(ds,h,flush=True)
    return out,logs
if __name__=='__main__':
    ans=parallel(run_s,[(d,h) for d in DS for h in FOLDS])
    pd.DataFrame(sum([v for v,_ in ans],[]),columns=['ds','h','seed','arm','unused','steps','lastloss','group_residual']).drop(columns='unused').to_csv(D/'S_training.csv',index=False)
    pd.DataFrame(sum([v for _,v in ans],[]),columns=['ds','h','axis','training_windows','max_archive_delta','tv_mean','tv_max','tv_over_1e_8','top1_flips','max_feature_diff']).to_csv(D/'teacher_reversal.csv',index=False)
