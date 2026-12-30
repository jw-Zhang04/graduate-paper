import ast,hashlib,itertools,os
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parent;V=H.parents[1];ROOT=V.parent;DATA=ROOT.parents[1]/'data'
PREP=V/'parallel_20261230/algorithm_pilot/paired_prepare.py'
src=ast.parse(PREP.read_text(encoding='utf-8-sig'))
ns=globals().copy()
for n in src.body:
    if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('FILES','LABELS') or isinstance(n,ast.FunctionDef) and n.name in ('read','interp'):
        exec(compile(ast.Module(body=[n],type_ignores=[]),str(PREP),'exec'),ns)
rng=np.random.default_rng(970301)
names=['lnRMS','q90_RMS','freq05_15','freq2_3','freq35_8','freq_centroid','peak_acf','lag_of_peak_s']
def desc(x):
    x=x.astype('float64');z=x-x.mean(1,keepdims=True);e=np.linalg.norm(z,axis=2)
    rms=np.sqrt(np.mean(e**2,axis=1));power=(abs(np.fft.rfft(z*np.hanning(100)[None,:,None],axis=1))**2).sum(2);f=np.fft.rfftfreq(100,1/50)
    pw=power[:,1:].sum(1)+1e-15
    def band(lo,hi):return power[:,(f>=lo)&(f<=hi)].sum(1)/pw
    lags=np.arange(15,51); ac=np.column_stack([(z[:,:-i]*z[:,i:]).sum((1,2))/(np.sqrt((z[:,:-i]**2).sum((1,2))*(z[:,i:]**2).sum((1,2)))+1e-15) for i in lags])
    return np.column_stack([np.log(np.maximum(rms,1e-10)),np.quantile(e,.9,axis=1)/(rms+1e-15),band(.5,1.5),band(2,3),band(3.5,8),(power[:,1:]*f[1:]).sum(1)/pw,ac.max(1),lags[ac.argmax(1)]/50]),e
def coupling(a,b,offset):
    a=a-a.mean(1,keepdims=True);b=b-b.mean(1,keepdims=True)
    scale=np.sqrt((a*a).sum(1)*(b*b).sum(1))+1e-15
    def cc(i):
        q=(np.arange(100)[None,:]-offset[:,None]-i)%100
        return (a*np.take_along_axis(b,q,axis=1)).sum(1)/scale
    return np.column_stack([cc(0),cc(5)-cc(-5),cc(10)-cc(-10)])
pairs={'MOT':('up','down'),'AICOS':('walk','down'),'WISDM':('walk','stairs'),'KU':('walk','up')}
cmp=[('A_shape','A_RMS'),('A_G_sync','A_D_sync'),('A_G_sync','A_G_shuf'),('A_G','A_shape'),('A_G_sync','A_G')]
pers=[];concept=[];dev=[];summ=[];eff=[];hashes=[]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''):h.update(b)
    return h.hexdigest()
sources=[PREP,Path(__file__),H/'PROTOCOL.md',ROOT/'mechanism_20261222/projection/boundary/matched/folds.csv']
for ds,primary in pairs.items():
    t,x=ns['read'](ds);assert set(t.fold)=={1,2,3}
    t=t.assign(label=np.array(ns['LABELS'][ds].split())[t.y])
    ix=t.label.isin(['walk','up','down','stairs']).values;t=t[ix].reset_index(drop=True);x=x[ix]
    A,a=desc(x[:,:,:3]);G,g=desc(x[:,:,3:]);D,d=desc(np.diff(x[:,:,:3],axis=1,prepend=x[:,:1,:3]))
    offsets=np.array([20+int(hashlib.sha256((ds+':'+str(i)).encode()).hexdigest()[:8],16)%61 for i in t.row]);zero=np.zeros(len(t),int)
    arms={'A_RMS':A[:,:1],'A_shape':A,'A_G':np.c_[A,G],'A_D_sync':np.c_[A,D,coupling(a,d,zero)],'A_G_sync':np.c_[A,G,coupling(a,g,zero)],'A_G_shuf':np.c_[A,G,coupling(a,g,offsets)]}
    for X in arms.values():assert np.isfinite(X).all()
    for ab in [primary]+[k for k in itertools.combinations(['walk','up','down'],2) if set(k)!=set(primary) and set(k)<=set(t.label)]:
        pair='/'.join(ab);mask=t.label.isin(ab).values
        u=t[mask].reset_index(drop=True); y=(u.label==ab[1]).astype(int).to_numpy(); person=u.person.to_numpy();fold=u.fold.to_numpy()
        for nm,X in arms.items():
            X=X[mask];p=np.full(len(u),np.nan)
            for h in (1,2,3):
                tr=fold!=h;te=~tr;assert set(person[tr]).isdisjoint(person[te])
                wt=(1/u[tr].groupby(['person','label']).row.transform('size')).to_numpy();wt*=len(wt)/wt.sum()
                ss=StandardScaler().fit(X[tr],sample_weight=wt)
                m=LogisticRegression(C=1,solver='lbfgs',max_iter=500).fit(ss.transform(X[tr]),y[tr],sample_weight=wt)
                p[te]=m.predict_proba(ss.transform(X[te]))[:,1]
            assert np.isfinite(p).all(); correct=((p>=.5)==y)
            for pid,ii in u.groupby('person').indices.items():
                yi=y[ii];assert len(np.unique(yi))==2
                r0,r1=[correct[ii][yi==k].mean() for k in [0,1]]
                pers.append([ds,pair,pid,nm,len(ii),r0,r1,(r0+r1)/2,roc_auc_score(yi,p[ii])])
            if ds=='AICOS':
                for (pid,dv,lab),ii in u.groupby(['person','device','label']).indices.items():dev.append([ds,pair,pid,dv,lab,nm,len(ii),correct[ii].mean()])
        if ab==primary:
            FF=np.c_[A,G,coupling(a,g,zero)][mask]; fn=['A_'+n for n in names]+['G_'+n for n in names]+['AG_env_zero','AG_asym5','AG_asym10']
            for j,f in enumerate(fn):
                delta=[];by=[]
                for pid,ii in u.groupby('person').indices.items():
                    m0,m1=[np.median(FF[ii,j][y[ii]==k]) for k in [0,1]];delta.append(m1-m0);by.append((m0,m1))
                concept.append([ds,pair,f,*np.median(by,axis=0),np.median(delta),np.sum(np.array(delta)>0),len(delta)])
    print(ds,len(t),t.person.nunique(),flush=True)
    sources.extend([DATA/ns['FILES'][ds],ROOT/'independent_20261222/results/train.csv' if ds=='AICOS' else ROOT/'selection/results'/ds/'train.csv.gz'])
P=pd.DataFrame(pers,columns='ds pair person arm n recall0 recall1 ba auc'.split());P.to_csv(H/'subject_metrics.csv',index=False)
for (ds,pair),t in P.groupby(['ds','pair']):
    for arm,tt in t.groupby('arm'):
        summ.append([ds,pair,int(pair=='/'.join(pairs[ds])),arm,len(tt),tt.n.sum(),*tt[['recall0','recall1','ba','auc']].mean()])
    for a,b in cmp:
        v=(t[t.arm==a].set_index('person').ba-t[t.arm==b].set_index('person').ba).to_numpy()*100
        lo,hi=np.quantile(v[rng.integers(len(v),size=(5000,len(v)))].mean(1),[.025,.975])
        eff.append([ds,pair,int(pair=='/'.join(pairs[ds])),a+' minus '+b,v.mean(),lo,hi,(v>1e-12).sum(),(abs(v)<=1e-12).sum(),len(v)])
for n,recs,cols in [('summary',summ,'ds pair primary arm subjects windows recall0 recall1 ba auc'),('effects',eff,'ds pair primary contrast pp lo hi improved tied n'),('concepts',concept,'ds pair feature action0_med action1_med med_person_diff positive n'),('aicos_device',dev,'ds pair person device label arm n recall')]:
    pd.DataFrame(recs,columns=cols.split()).to_csv(H/(n+'.csv'),index=False,float_format='%.8f')
for p in sources:hashes.append([p.relative_to(ROOT.parents[1]),p.stat().st_size,sha(p)])
pd.DataFrame(hashes,columns=['relative_path','bytes','sha256']).to_csv(H/'source_hashes.csv',index=False)
print('DONE',flush=True)
