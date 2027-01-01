"""Run with python -B check.py. Uses local archive paths of the original studies."""
from pathlib import Path
import os, sys, io, zipfile
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
D=Path(__file__).resolve().parent
V=D.parent
R=V/'runs'/D.name
R.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(V.parent),str(V.parent/'base_ce'),str(V/'parallel_20261230/algorithm_pilot')]
from model import Student
from validation_20261229.collection_check import SEEDS,LABELS
torch.set_num_threads(1)
PAIRS={'MOT':[('up','down')],'AICOS':[('up','walk'),('walk','down')]}
def weights(p,y):
    _,i,n=np.unique(np.c_[p,y],axis=0,return_counts=True,return_inverse=True)
    w=1/n[i]
    return w/w.sum()

def lin(x,w,y):
    mu=w@x
    sd=np.sqrt(w@(x-mu)**2).clip(1e-8)
    a=(x-mu)/sd
    return mu,np.linalg.solve((a.T*w)@a+.1*np.eye(a.shape[1]),a.T@(w*y))/sd

def feat(x,ds):
    if ds=='MOT':
        r=x-x.mean(2,keepdim=True)
        pw=torch.fft.rfft(r*torch.hann_window(100,periodic=False,dtype=x.dtype)).abs().square().sum(1)
        return (pw[:,1:4].sum(1)/pw[:,1:].sum(1).clamp_min(1e-15))[:,None]
    u=x[:,:,1:-1].norm(dim=1)
    v=(x[:,:,2:]-x[:,:,:-2]).norm(dim=1)
    u=u-u.mean(1,keepdim=True)
    v=v-v.mean(1,keepdim=True)
    z=[]
    for l in (1,2,4,8):
        for a in (u,v):
            q=a[:,l:]-a[:,:-l]
            z.append(q.pow(3).sum(1)/q.abs().pow(3).sum(1).clamp_min(1e-25))
        z.append((u[:,:-l]*v[:,l:]-v[:,:-l]*u[:,l:]).sum(1)/(u.norm(dim=1)*v.norm(dim=1)).clamp_min(1e-25))
    return torch.stack(z,1)

def direction(ds,fx,t,a,b,h):
    if ds=='MOT':return np.ones(1)
    i=(t.fold!=h)&t.y.isin([a,b])
    y=t.y.values[i]
    return lin(fx[i],weights(t.person.values[i],y),np.where(y==a,1.,-1.))[1]

def auc(s,m):
    return 100*(rankdata(s)[m].mean()-(m.sum()+1)/2)/(~m).sum()

def score(ds,pair,t,c,z,base,a,b,arm,sensitivity=False):
    p=t.person.to_numpy()
    y=t.y.to_numpy()
    g=t.trial if ds=='MOT' else t.name
    group=pd.DataFrame(dict(person=p,y=y,rec=g.values)).groupby(['person','y','rec']).indices
    rng=np.random.default_rng(1337)
    perm=np.arange(len(y))
    rc=np.zeros(len(y))
    dif=z[:,a]-z[:,b]
    for ids in group.values():
        perm[ids]=rng.permutation(ids)
        if len(ids)>1:
            rc[ids]=(rankdata(c[ids])-0.5*len(ids)-.5)*(rankdata(dif[ids])-0.5*len(ids)-.5)*12/(len(ids)**2-1)
    # A head may only change the order of the top two when they are exactly the pair.
    gate=np.isin(np.argsort(z,axis=1)[:,-2:],[a,b]).all(1)
    logits=z-z.mean(1,keepdims=True)
    methods=[logits,np.c_[logits,c],np.c_[logits,c[perm]]]
    # Follow-up: average over reshuffles within recordings vs across actions of a person.
    if arm in ('Prior6','CE','Prior3') and sensitivity:
        for groups in (group,pd.Series(p).groupby(p).indices):
            for _ in range(12):
                ids=np.arange(len(p))
                for ix in groups.values():ids[ix]=rng.permutation(ix)
                methods.append(np.c_[logits,c[ids]])
    out=[]
    for person in np.unique(p):
        test=p==person
        fit=~test
        w=weights(p[fit],y[fit])
        target=np.where(y[fit]==a,1.,-1.)
        m=y[test]==a
        def avg(s):return 50*(np.mean(s[m])+np.mean(s[~m]))
        calls=z[test].argmax(1)
        correct=calls==y[test]
        old=base[test].argmax(1)==y[test]
        scores=[]
        for xx in methods:
            mu,beta=lin(xx[fit],w,target)
            scores.append((xx[test]-mu)@beta)
        pred=[np.where(gate[test],np.where(s>0,a,b),calls)==y[test] for s in scores]
        u,v,r=pred[:3]
        d=dif[test]
        win=np.where(m,d>=0 if a<b else d>0,d<=0 if b<a else d<0)
        assert not (correct&~win).any()
        # Wrong predictions may also move from one rival to another.
        recs=[ids for ids in group.values() if test[ids[0]] and len(ids)>1]
        vals=dict(n=test.sum(),cue_auc=auc(c[test],m),model_auc=auc(d,m),recall=avg(correct),
              pair_win=avg(win),third_loss=avg(win&~correct),
              first_rival=100*(calls[m]==b).mean(),second_rival=100*(calls[~m]==a).mean(),
              first=100*correct[m].mean(),second=100*correct[~m].mean(),
              fix=avg(correct&~old),harm=avg(~correct&old),net=avg(correct.astype(float)-old),
              within_rho=np.mean([rc[ix].mean() for ix in recs]) if recs else np.nan,
              gate=avg(gate[test]),head=avg(u),plus=avg(v),cue_gain=avg(v.astype(float)-u),
              vs_native=avg(v.astype(float)-correct),vs_shuffle=avg(v.astype(float)-r),
              cue_fix=avg(v&~u),cue_harm=avg(~v&u),
              auc_gain=auc(scores[1],m)-auc(scores[0],m),auc_shuffle=auc(scores[1],m)-auc(scores[2],m))
        assert np.isclose(vals['cue_fix']-vals['cue_harm'],vals['cue_gain'])
        assert np.isclose(vals['pair_win']-vals['third_loss'],vals['recall'])
        if len(pred)>3:
            for key,start in [('rec',3),('people',15)]:
                vals['vs_'+key]=avg(v)-np.mean([avg(x) for x in pred[start:start+12]])
                vals['auc_vs_'+key]=auc(scores[1],m)-np.mean([auc(x,m) for x in scores[start:start+12]])
        out.append(dict(ds=ds,pair=pair,arm=arm,person=person,**vals))
    return out

def formal():
    from validation_20261229.teachers import load
    rows=[]
    for ds,pairs in PAIRS.items():
        d,_,x,t,q=load(ds)
        fx=feat(x.double(),ds).numpy()
        fq=feat(q.double(),ds).numpy()
        for first,second in pairs:
            a,b=[LABELS[ds].index(l) for l in (first,second)]
            for h in range(4):
                it=t.fold==h
                mask=t.y[it].isin([a,b]).to_numpy()
                sub=t[it][mask]
                assert set(d.person[d.fold!=h]).isdisjoint(sub.person)
                c=fq[it][mask]@direction(ds,fx,d,a,b,h)
                for tag,arms in [('fixed','CE LS10 Prior3 Prior6 SFixed3 SFixed6'),('performance','CE LS KD LowKD Prior3 Prior6 SFixed6')]:
                    for seed in SEEDS:
                        path=(f'fixed/{ds}_{h}_{seed}_1200_w1' if tag=='fixed' else f'performance/outer/{ds}_{h}_{seed}_w1')
                        with np.load(V/'runs'/(path+'.npz')) as f:
                            for col in ('person','y'):np.testing.assert_array_equal(f[col],t[col][it])
                            base=f['CE'][mask]
                            for arm in arms.split():
                                z=f[arm][mask].astype(float)
                                for row in score(ds,first+'_'+second,sub,c,z,base,a,b,arm,tag=='fixed'):
                                    rows.append(dict(tag=tag,seed=seed,fold=h,**row))
            print(ds,first,second,len(rows),flush=True)
    extras=['vs_rec','vs_people','auc_vs_rec','auc_vs_people']
    report([{k:r[k] for k in ['tag','ds','pair','arm','person','fold','seed']+extras}
            for r in rows if 'vs_rec' in r],'shuffle')
    report([{k:v for k,v in r.items() if k not in extras} for r in rows],'natural')

def report(rows,name):
    frame=pd.DataFrame(rows)
    assert not frame.duplicated(['tag','ds','pair','arm','person','seed']).any()
    frame.to_csv(R/(name+'_seed.csv.gz'),index=False)
    people=frame.drop(columns=['fold','seed']).groupby(['tag','ds','pair','arm','person']).mean()
    people.to_csv(R/(name+'_person.csv'))
    keys=['tag','ds','pair']
    rows=[]
    for (tag,ds,pair),grp in people.groupby(keys):
        sets={arm:s.droplevel(keys+['arm']) for arm,s in grp.groupby('arm')}
        for a,b in [('Prior6','Prior3'),('Prior6','LowKD'),('SFixed6','SFixed3'),('S6a','S3a'),('Prior6','CE'),('S6a','CE'),('SFixed6','CE')]:
            if a in sets and b in sets:sets[a+'-'+b]=sets[a]-sets[b]
        rng=np.random.default_rng(3001 if ds=='MOT' else 3002)
        n=len(sets['CE'])
        w=rng.multinomial(n,np.full(n,1/n),size=10000)/n
        for arm,s in sets.items():
            assert s.index.equals(sets['CE'].index) and np.isfinite(s.values).all()
            lo,hi=np.quantile(w@s.to_numpy(),[.025,.975],axis=0)
            for key,mean,l,h in zip(s.columns,s.mean(),lo,hi):
                rows.append(dict(tag=tag,ds=ds,pair=pair,arm=arm,metric=key,n=n,mean=mean,lo=l,hi=h,pos=(s[key]>1e-10).sum(),neg=(s[key]<-1e-10).sum()))
    pd.DataFrame(rows).to_csv(D/(name+'.csv'),index=False,float_format='%.8g')
if __name__=='__main__':formal()
