"""CPU only. Source-person fitted probes, current window alone at inference. No training/CNN update."""
from __future__ import annotations
import os
for q in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[q]="1"
import hashlib,json,time
from pathlib import Path
from zipfile import ZipFile
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from scipy.special import log_softmax
OUT=Path(__file__).resolve().parent
K=OUT.parents[1]; ROOT=K.parents[1]; DATA=ROOT/'data'; CACHE=ROOT/'archives/HAR_20261226/matched_cnn'
SEEDS=(9101,9102,9103,9201,9202,9203)
METHODS=['LS10','plus_even','plus_arrow','plus_abs','plus_random','plus_reverse']
def getdata(ds):
    if ds=='MOT':
        src=K/'selection/results/MOT'; d=pd.read_csv(src/'train.csv.gz'); ev=pd.read_csv(src/'evaluation.csv.gz')
        d['row']=np.arange(len(d)); eidx=ev.paired_row.to_numpy()
        cols=['person','fold','y','trial','start']
        pd.testing.assert_frame_equal(d.iloc[eidx][cols].reset_index(drop=True),ev[cols])
        x=np.empty((len(d),100,3),'f')
        with ZipFile(DATA/'MotionSense_A_DeviceMotion.zip') as z:
            for (p,y,tr),i in d.groupby(['person','y','trial']).indices.items():
                act=('dws','ups','wlk','jog','std','sit')[y]
                with z.open(f'A_DeviceMotion_data/{act}_{tr}/sub_{p}.csv') as f:
                    c=['userAcceleration.'+t for t in 'xyz']; a=pd.read_csv(f,usecols=c)[c].to_numpy()
                x[i]=a[d.start.to_numpy()[i,None]+np.arange(100)]
        assert x.shape==(13952,100,3) and len(ev)==10709
    else:
        base=DATA/'UCI HAR Dataset/train'; groups=((7,23,8,14,1),(6,22,27,21),(11,16,17,15),(19,25,26,5))
        fold={p:i for i,g in enumerate(groups) for p in g}
        ids=np.loadtxt(base/'subject_train.txt',dtype=int); keep=np.isin(ids,list(fold))
        def selected(name,dtype=float):
            with (base/name).open() as f: return np.loadtxt((s for j,s in enumerate(f) if keep[j]),dtype=dtype)
        y=selected('y_train.txt',int)-1; ids=ids[keep]; d=pd.DataFrame(dict(row=np.flatnonzero(keep),person=ids,y=y,fold=[fold[p] for p in ids]))
        x=np.stack([selected(f'Inertial Signals/body_acc_{c}_train.txt') for c in 'xyz'],2);eidx=np.arange(len(d))
        assert x.shape==(5902,128,3) and d.person.nunique()==17
    assert np.isfinite(x).all() and d.groupby('person').fold.nunique().max()==1
    return d,x,eidx
def features(x):
    # use double precision; work in batches
    x=x.astype(float); N=x.shape[1]; m=np.linalg.norm(x,axis=-1); ct=x-x.mean(1,keepdims=True)
    amp=np.sqrt((m*m).mean(1)); v=x/np.maximum(amp[:,None,None],1.e-15); u=m/np.maximum(amp[:,None],1.e-15);ct=ct/np.maximum(amp[:,None,None],1.e-15)
    f=[np.log(np.maximum(amp,1.e-15))];f.extend(np.quantile(u,[.10,.25,.50,.75,.90],axis=1));f.extend([u.std(1),np.mean((u-u.mean(1,keepdims=True))**3,1)])
    f.extend(np.linalg.eigvalsh(ct.transpose(0,2,1)@ct/N).T)
    fr=np.fft.rfftfreq(N,1/50)
    power=np.sum(np.abs(np.fft.rfft(ct,axis=1))**2,axis=2)
    for lo,hi in [(0.25,1),(1,2),(2,4),(4,8),(8,16),(16,26)]:
        f.append(np.log1p(power[:,(fr>=lo)&(fr<hi)].sum(1)/N**2*100))
    odd=[]
    for k in [1,2,4,8,16]:
        dm=u[:,k:]-u[:,:-k];dv=v[:,k:]-v[:,:-k];dv2=(dv*dv).sum(-1); e2=dv2.mean(1);dm2=(dm*dm).mean(1)
        f.extend([np.log1p(e2),np.log1p(dm2)])
        odd.append((dm**3).mean(1)/np.maximum(dm2**1.5,1.e-12))
        odd.append((dm*dv2).mean(1)/np.maximum(np.sqrt(dm2)*e2,1.e-12))
        a,b,c=ct[:,:-2*k,:],ct[:,k:-k,:],ct[:,2*k:,:];p=np.cross(a,b)
        odd.append((p*c).sum(-1).mean(1)/np.maximum(np.mean(np.linalg.norm(a,axis=-1)*np.linalg.norm(b,axis=-1)*np.linalg.norm(c,axis=-1),axis=1),1.e-12))
    return np.column_stack(f),np.column_stack(odd)
def wf(p,y): 
    pairs=np.column_stack([p,y]);_,idx,cnt=np.unique(pairs,axis=0,return_inverse=True,return_counts=True)
    w=1/cnt[idx];return w/w.mean()
def logistic(x,y,p,test):
    w=wf(p,y); ss=StandardScaler().fit(x,sample_weight=w);xx=ss.transform(x)
    m=LogisticRegression(C=1,solver='lbfgs',max_iter=1000,tol=1.e-8).fit(xx,y,sample_weight=w)
    assert m.n_iter_.max()<1000
    return m.predict_log_proba(ss.transform(test))
def metrics(y,p,ds):
    m=np.bincount(6*y+p,minlength=36).reshape(6,6); f=200*np.diag(m)/np.maximum(m.sum(0)+m.sum(1),1)
    h=[0,1,2]; w=2 if ds=='MOT' else 0; st=[c for c in h if c!=w]
    return dict(f1=f.mean(),hard=f[h].mean(),walk_stair=100*m[w,st].sum()/m[w].sum(),stair_walk=100*np.mean([m[c,w]/m[c].sum() for c in st]),**{f'c{c}':f[c] for c in range(6)})
def reportdiff(vals):
    a=np.array(vals); rng=np.random.default_rng(20261226);idx=rng.integers(len(a),size=(10000,len(a)));lo,hi=np.quantile(a[idx].mean(1),[.025,.975]);return dict(delta=a.mean(),lo=lo,hi=hi,n=len(a),positive=(a>0).sum())
def main():
    scores=[];probes=[]; tests=[]; base_hashes=[]; preds={}
    for ds in ['MOT','UCI']:
        d,x,ev=getdata(ds);p=d.person.to_numpy();y=d.y.to_numpy();fold=d.fold.to_numpy();row=d.row.to_numpy(); hard=np.arange(3)
        # self tests before evaluating any labels: even/odd parity, rotation and positive rescaling
        s=x[np.linspace(0,len(x)-1,13,dtype=int)].astype(float); e0,o0=features(s);er,orr=features(s[:,::-1,:])
        Q=np.linalg.qr(np.random.default_rng(4).normal(size=(3,3)))[0]; Q[:,0]*=np.linalg.det(Q)
        eq,oq=features(s@Q);ec,oc=features(2.5*s);test=dict(ds=ds,reverse_even=np.max(abs(e0-er)),reverse_odd=np.max(abs(o0+orr)),rotate_even=np.max(abs(eq-e0)),rotate_odd=np.max(abs(oq-o0)),scale_even=np.max(abs(ec[:,1:]-e0[:,1:])),scale_odd=np.max(abs(oc-o0)),scale_log=np.max(abs(ec[:,0]-e0[:,0]-np.log(2.5))))
        assert max(v for k,v in test.items() if k!='ds')<1.e-8;tests.append(test)
        batches=[features(x[j:j+256]) for j in range(0,len(x),256)]; E=np.concatenate([v[0] for v in batches]);O=np.concatenate([v[1] for v in batches]);assert E.shape[1]==27 and O.shape[1]==15 and np.isfinite(np.c_[E,O]).all()
        # Per-window sign intervention, one common sign for all odd coordinates. Independent of y, folds and raw values.
        sign=np.random.default_rng(94262026).choice([-1.,1.],len(y))[:,None];R=O*sign
        for h in range(4):
            ti=np.flatnonzero((fold!=h)&np.isin(y,hard));ei=ev[fold[ev]==h];assert not set(p[ti]).intersection(p[ei])
            kx=dict(rms=E[:,:1],even=E,arrow=np.c_[E,O],absmag=np.c_[E,abs(O)],random=np.c_[E,R])
            t={key:logistic(mat[ti],y[ti],p[ti],mat[ei]) for key,mat in kx.items()}
            t['reverse']=logistic(kx['arrow'][ti],y[ti],p[ti],np.c_[E[ei],-O[ei]])
            assert sorted(set(y[ti]))==list(hard)
            for key,a in t.items():
                for uid in np.unique(p[ei]):
                    i=(p[ei]==uid)&(y[ei]<3);yy=y[ei][i];pr=a[i].argmax(1);w=wf(p[ei][i],yy);m=np.bincount(3*yy+pr,minlength=9).reshape(3,3);f3=200*np.diag(m)/(m.sum(1)+m.sum(0))
                    probes.append(dict(ds=ds,fold=h,person=uid,method=key,n=len(yy),hard_only_macro=f3.mean(),hard_logloss=np.average(-a[np.flatnonzero(i),yy],weights=w)))
            corr=dict(LS10=np.zeros_like(t['even']),plus_even=t['even']-t['rms'],plus_arrow=t['arrow']-t['even'],plus_abs=t['absmag']-t['even'],plus_random=t['random']-t['even'],plus_reverse=t['reverse']-t['even'])
            pp={key:[] for key in METHODS}
            for seed in SEEDS:
                path=CACHE/f'{ds}_body/test_{seed}_{h}.npz';base_hashes.append(dict(ds=ds,fold=h,seed=seed,name=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
                with np.load(path,allow_pickle=False) as f:
                    np.testing.assert_array_equal(f['person'],p[ei]);np.testing.assert_array_equal(f['y'],y[ei]);np.testing.assert_array_equal(f['row'],row[ei]);z=f['ls'].astype(float)
                base=z.argmax(1);take=base<3
                for key,c in corr.items():
                    pred=base.copy();pred[take]=(z[take,:3]+c[take]).argmax(1);pp[key].append(pred)
                    assert np.array_equal(pred<3,base<3) and np.array_equal(pred[~take],base[~take]);assert key!='LS10' or np.array_equal(pred,base)
                    for uid in np.unique(p[ei]):
                        i=p[ei]==uid;m=metrics(y[ei][i],pred[i],ds); scores.append(dict(ds=ds,fold=h,seed=seed,person=uid,method=key,**m))
            preds.update({f'{ds}_{h}_{key}':np.array(v,dtype=np.int8) for key,v in pp.items()});preds.update({f'{ds}_{h}_{key}':val for key,val in [('row',row[ei]),('y',y[ei]),('person',p[ei])]})
    sf=pd.DataFrame(scores);pf=pd.DataFrame(probes);sh=sf.groupby(['ds','person','method']).mean(numeric_only=True).reset_index()
    rows=[]
    for ds,df in sh.groupby('ds'):
        wide=df.pivot(index='person',columns='method',values=['f1','hard','walk_stair','stair_walk',*['c'+str(i) for i in range(6)]])
        for met in wide.columns.levels[0]:
            for a,b in [(k,'LS10') for k in METHODS[1:]]+[('plus_arrow',k) for k in ('plus_abs','plus_random','plus_reverse','plus_even')]:
                r=reportdiff(wide[met,a]-wide[met,b]);rows.append(dict(ds=ds,metric=met,a=a,b=b,**r))
    for ds,df in pf.groupby('ds'):
        wide=df.pivot(index='person',columns='method',values=['hard_only_macro','hard_logloss'])
        for met in wide.columns.levels[0]:
            for a,b in [('arrow',k) for k in ('rms','even','absmag','random','reverse')]:
                rows.append(dict(ds=ds,metric=met,a=a,b=b,**reportdiff(wide[met,a]-wide[met,b])))
    table=pd.DataFrame(rows)
    for name,val in [('people_seed',sf),('probes_people',pf),('summary',table),('parity',pd.DataFrame(tests)),('source_hash',pd.DataFrame(base_hashes))]: val.to_csv(OUT/f'{name}.csv',index=False)
    np.savez_compressed(OUT/'predictions.npz',**preds)
    print(table[table.metric.isin(['f1','hard','walk_stair','stair_walk','hard_only_macro']) & ((table.a=='plus_arrow')|(table.a=='arrow'))].round(3).to_string(index=False),flush=True)
    print('matched base',sh[sh.method=='LS10'].groupby('ds')[['f1','hard','walk_stair','stair_walk']].mean().to_dict(),flush=True)
if __name__=='__main__':main()
