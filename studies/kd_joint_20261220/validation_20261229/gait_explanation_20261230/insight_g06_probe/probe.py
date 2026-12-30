from pathlib import Path
import ast,hashlib
H=Path(__file__).resolve().parent; OLD=H.parent/'biomechanics_probe'/'probe.py'
# Reuse the exact frozen functions and setup only, not execution loop.
src=OLD.read_text(encoding='utf-8-sig'); tree=ast.parse(src)
head=[]
for n in tree.body:
    if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple) and isinstance(n.iter,ast.Call) and ast.unparse(n.iter)=='pairs.items()':break
    head.append(n)
ns={'__file__':str(OLD),'__name__':'_frozen_'}
exec(compile(ast.Module(body=head,type_ignores=[]),str(OLD),'exec'),ns)
import os
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from scipy.spatial.distance import cdist
read=ns['ns']['read']; label=ns['ns']['LABELS'];desc=ns['desc'];coupling=ns['coupling']
rng=np.random.default_rng(970302)
contrasts=[('A_G_sync','A_D_sync'),('A_G_sync','A_G_shuf'),('A_G_sync','A_shape')]
raw=[];ps=[];th=[];cover=[];pairsout=[]
for ds,ab in ns['pairs'].items():
    t,x=read(ds);assert set(t.fold)=={1,2,3}
    t=t.assign(label=np.array(label[ds].split())[t.y])
    q=t.label.isin(ab).to_numpy();t=t[q].reset_index(drop=True);x=x[q]
    assert t.groupby('person').fold.nunique().eq(1).all()
    y=(t.label==ab[1]).astype(int).to_numpy();fold=t.fold.to_numpy()
    A,a=desc(x[:,:,:3]);G,g=desc(x[:,:,3:]);D,d=desc(np.diff(x[:,:,:3],axis=1,prepend=x[:,:1,:3]))
    offsets=np.array([20+int(hashlib.sha256((ds+':'+str(i)).encode()).hexdigest()[:8],16)%61 for i in t.row]);zero=np.zeros(len(t),int)
    arms={'A_RMS':A[:,:1],'A_shape':A,'A_G':np.c_[A,G],'A_D_sync':np.c_[A,D,coupling(a,d,zero)],'A_G_sync':np.c_[A,G,coupling(a,g,zero)],'A_G_shuf':np.c_[A,G,coupling(a,g,offsets)]}
    z=x[:,:,:3].astype('float64');z-=z.mean(1,keepdims=True);z/=np.maximum(np.sqrt(np.mean(z*z,axis=(1,2),keepdims=True)),1e-15);z=z.reshape(len(z),-1)
    rows=[]
    for (pid,dev),ix in t.groupby(['person','device']).indices.items():
        ia=ix[y[ix]==0];ib=ix[y[ix]==1]
        if not len(ia) or not len(ib):continue
        ia=ia[np.argsort(t.row.iloc[ia].to_numpy(),kind='stable')];ib=ib[np.argsort(t.row.iloc[ib].to_numpy(),kind='stable')]
        dis=cdist(z[ia],z[ib])/np.sqrt(z.shape[1])
        ua=set();ub=set()
        for k in np.argsort(dis.ravel(),kind='stable'):
            i,j=divmod(k,len(ib))
            if i in ua or j in ub:continue
            ua.add(i);ub.add(j);rows.append([pid,dev,fold[ia[i]],ia[i],ib[j],dis[i,j]])
            if len(ua)==min(len(ia),len(ib)):break
        assert len(ua)==min(len(ia),len(ib))
    R=pd.DataFrame(rows,columns='person device fold ia ib distance'.split())
    assert not R.ia.duplicated().any() and not R.ib.duplicated().any() and np.all(fold[R.ia]==fold[R.ib])
    R['close']=False
    for h in (1,2,3):
        sel=R.fold==h;v=R[~sel].groupby('person').distance.median().median();R.loc[sel,'close']=R.loc[sel,'distance']<=v
        th.append([ds,h,v,R.loc[sel,'person'].nunique(),sel.sum(),R.loc[sel,'close'].sum()])
    both=R.groupby('person').close.nunique();common=both[both==2].index
    R['common']=R.person.isin(common)
    cover.append([ds,'/'.join(ab),t.person.nunique(),R.person.nunique(),len(common),len(R),R.close.sum(),(R.common&R.close).sum(),(R.common&~R.close).sum(),R.loc[R.close,'distance'].mean(),R.loc[~R.close,'distance'].mean()])
    pA={}
    for nm,X in arms.items():
        p=np.full(len(t),np.nan)
        for h in (1,2,3):
            tr=fold!=h;te=~tr;assert set(t.person[tr]).isdisjoint(t.person[te])
            wt=(1/t[tr].groupby(['person','label']).row.transform('size')).to_numpy();wt*=len(wt)/wt.sum()
            ss=StandardScaler().fit(X[tr],sample_weight=wt)
            m=LogisticRegression(C=1,solver='lbfgs',max_iter=500).fit(ss.transform(X[tr]),y[tr],sample_weight=wt)
            p[te]=m.predict_proba(ss.transform(X[te]))[:,1]
        assert np.isfinite(p).all()
        v=p[R.ia];w=p[R.ib];pA[nm]=(v,w)
        R[nm+'_rank']=(w>v).astype(float)+.5*(w==v);R[nm+'_split']=(v<.5)&(w>=.5);R[nm+'_endpoints']=.5*((v<.5).astype(float)+(w>=.5).astype(float))
    for pid,gp in R[R.common].groupby('person'):
        for close,sub in gp.groupby('close'):
            for nm in arms:
                for metric in ['rank','split','endpoints']:
                    ps.append([ds,'/'.join(ab),pid,int(close),nm,metric,len(sub),sub[nm+'_'+metric].mean()])
    R['ds']=ds;R['pair']='/'.join(ab);R['row_a']=t.row.iloc[R.ia].to_numpy();R['row_b']=t.row.iloc[R.ib].to_numpy()
    for nm,(v,w) in pA.items():R[nm+'_p_a']=v;R[nm+'_p_b']=w
    pairsout.append(R.drop(columns=['ia','ib']))
    print(ds,cover[-1],flush=True)
df=pd.DataFrame(ps,columns='ds pair person close arm metric n value'.split())
df.to_csv(H/'person.csv',index=False)
pd.concat(pairsout,ignore_index=True).to_csv(H/'pairs.csv.gz',index=False,compression='gzip')
cols='ds pair all_people matched_people common_people n_pairs n_close n_common_close n_common_nonclose mean_close_dist mean_nonclose_dist'
pd.DataFrame(cover,columns=cols.split()).to_csv(H/'coverage.csv',index=False)
pd.DataFrame(th,columns='ds fold distance_threshold held_people held_pairs held_close'.split()).to_csv(H/'thresholds.csv',index=False)
for (ds,pair,metric),q in df.groupby(['ds','pair','metric']):
    pv=q.pivot(index='person',columns=['arm','close'],values='value')
    for a,b in contrasts:
        c=(pv[(a,1)]-pv[(b,1)]).to_numpy()*100;f=(pv[(a,0)]-pv[(b,0)]).to_numpy()*100
        for k,v in [('close',c),('notclose',f),('close_minus_notclose',c-f)]:
            r=rng.integers(len(v),size=(5000,len(v)));lo,hi=np.quantile(v[r].mean(1),[.025,.975])
            raw.append([ds,pair,metric,a+' minus '+b,k,len(v),v.mean(),lo,hi,int((v>1e-12).sum())])
pd.DataFrame(raw,columns='ds pair metric contrast stratum people pp lo hi positive'.split()).to_csv(H/'effects.csv',index=False,float_format='%.8f')
# Source hashes reused from prior experiment; identify this code and protocol separately.
for p in (OLD,H/'PROTOCOL.md',H/'probe.py'):
    print(p.name,hashlib.sha256(p.read_bytes()).hexdigest())
print('DONE')

