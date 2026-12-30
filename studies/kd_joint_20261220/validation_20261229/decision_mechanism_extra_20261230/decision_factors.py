"""Locked prediction-only accounting. Run with repository .venv Python -B. No training, label fitting or changes to source artifacts."""
from pathlib import Path
import itertools, hashlib, json, sys
import numpy as np
import pandas as pd
from scipy.special import logsumexp, expit
OUT=Path(__file__).resolve().parent; V=OUT.parent; ROOT=V.parents[2]
DS=['AICOS','MOT','WISDM']; SEEDS=[9101,9102,9103,9201,9202,9203]
ALLORD=list(itertools.permutations(range(3)))
def summary(z,y,t):
    z=z.astype('float64')/t; ix=np.arange(len(y)); zy=z[ix,y].copy()
    z[ix,y]=-np.inf; j=z.argmax(axis=1); zm=z[ix,j]; denom=logsumexp(z,axis=1); odds=zy-denom
    u=expit(-odds); lnc=zm-denom; hhi=(np.exp(z-denom[:,None])**2).sum(1)
    assert np.all(np.isfinite(odds)) and np.all(u>0)
    return odds,lnc,j,u,hhi
def calc(y,z0,z1,t,indices):
    A=summary(z0,y,t); B=summary(z1,y,t); K=z0.shape[1]
    combos=[]
    for bits in range(8):
        o=(B if bits&1 else A)[0]; c=(B if bits&2 else A)[1]
        j=(B if bits&4 else A)[2]
        pred=np.where(o>c,y,np.where(o<c,j,np.minimum(y,j)))
        combos.append(pred)
    np.testing.assert_array_equal(combos[0],z0.argmax(1));np.testing.assert_array_equal(combos[7],z1.argmax(1))
    a,b=A[3]**2,B[3]**2; c,d=1+A[4],1+B[4]
    br0=a*c;br1=b*d; mass=(b-a)*(c+d)/2; concentration=(d-c)*(a+b)/2
    for z,br in ((z0,br0),(z1,br1)):
        zz=z.astype('float64')/t; p=np.exp(zz-logsumexp(zz,axis=1)[:,None]); p[np.arange(len(y)),y]-=1
        np.testing.assert_allclose(br,(p*p).sum(1),atol=1e-12,rtol=1e-12)
    np.testing.assert_allclose(mass+concentration,br1-br0,atol=1e-12)
    for h,ix in indices.items():
        cm=[np.bincount(y[ix]*K+p[ix],minlength=K*K).reshape(K,K) for p in combos]
        values=[]
        for m in cm:
            div=m.sum(1)+m.sum(0); f=np.divide(200*m.diagonal(),div,out=np.zeros(K),where=div!=0)
            assert (m.sum(1)>0).all()
            values.append(np.r_[f.mean(),100*m.trace()/m.sum(),f])
        values=np.array(values); contrib=[]
        for seq in ALLORD:
            delta=np.zeros((3,K+2)); bits=0
            for f in seq:
                n=bits|1<<f;delta[f]=values[n]-values[bits];bits=n
            contrib.append(delta)
        contrib=np.array(contrib); avg=contrib.mean(0); gap=values[-1]-values[0]
        np.testing.assert_allclose(avg.sum(0),gap,rtol=0,atol=1e-10)
        np.testing.assert_allclose(avg[2,1],0,rtol=0,atol=1e-12)
        stats={'F1':gap[0],'acc':gap[1],'nll':(np.logaddexp(0,-B[0][ix])-np.logaddexp(0,-A[0][ix])).mean(), 'brier':(br1-br0)[ix].mean(),'b_mass':mass[ix].mean(),'b_conc':concentration[ix].mean(),'different_rival_pct':100*(A[2][ix]!=B[2][ix]).mean()}
        for f,name in enumerate(['odds','cond_top','rival_id']):
            stats[name]=avg[f,0];stats[name+'_acc']=avg[f,1]
            stats[name+'_order_lo']=contrib[:,f,0].min();stats[name+'_order_hi']=contrib[:,f,0].max()
        yield h,len(ix),stats,avg[:,2:],gap[2:]
def main():
    rows=[];classes=[];manifest=[];nfit=0
    def one(path,stage,ds,seed,fold,comparisons):
        nonlocal nfit
        blob=hashlib.sha256(path.read_bytes()).hexdigest()
        with np.load(path,allow_pickle=False) as s:
            y=s['y'].astype(int);p=s['person']; indices={int(i):np.flatnonzero(p==i) for i in np.unique(p)}
            manifest.append((path.relative_to(ROOT).as_posix(),blob,len(y),len(indices)))
            for candidate,base,label in comparisons:
                z0=s[base];z1=s[candidate];assert z0.shape==z1.shape and z0.shape[0]==len(y)
                for t in (.5,1.,2.):
                    for who,n,info,cls,diff in calc(y,z0,z1,t,indices):
                        meta=dict(stage=stage,dataset=ds,seed=seed,fold=fold,person=who,n=n,T=t,contrast=label,comparator=base)
                        rows.append(dict(meta,**info))
                        if t==1:
                            for k in range(len(diff)):
                                classes.append(dict(meta,activity=k,classF1=diff[k],odds=cls[0,k],cond_top=cls[1,k],rival_id=cls[2,k]))
    for ds,fold,seed,steps,width in itertools.product(DS,range(4),SEEDS,(1200,2400),(1,2)):
        path=V/'runs'/'fixed'/f'{ds}_{fold}_{seed}_{steps}_w{width}.npz'
        pairs=([('Prior6','Prior3','Prior6-Prior3'),('Prior6','LS10','Prior6-LS10')]+[('Prior6',f'Rot{k}','Prior6-RotMean') for k in range(1,4 if ds=='WISDM' else 5)]) if width==1 else [('SFixed6','Prior3','S6-P3'),('SFixed6','Prior6','S6-P6'),('Prior3','LS10','P3-LS10')]
        one(path,f'fixed_{steps}_w{width}',ds,seed,fold,pairs)
    dot=ROOT/'archives/HAR_20261230/dot'
    for root in ('07_pms_supervision','17_pms_remaining_libraries'):
        fs=sorted((dot/root/'endpoints').glob('*/all_source_validation_logits.npz'));assert len(fs)==12
        for f in fs:
            ds,tr,val,sd=f.parent.name.split('_')
            one(f,'source_25K',ds,int(sd[1:]),int(val[1:]),[('S6','M6','S6-M6'),('S6','P3','S6-P3'),('M6','P6','M6-P6')])
    assert len(manifest)==312
    raw=pd.DataFrame(rows); classraw=pd.DataFrame(classes)
    def collapse(df,cls=False):
        # Average rotation comparators within person/seed; then equal seeds within person.
        keys=['stage','dataset','T','contrast','person']+(['activity'] if cls else [])
        num=[x for x in df.columns if x not in keys+['comparator','n','seed','fold']]
        return df.groupby(keys+['seed'],as_index=False)[num].mean().groupby(keys,as_index=False)[num].mean()
    by=collapse(raw);cl=collapse(classraw,True)
    group=['stage','dataset','T','contrast'];libs=by.groupby(group,as_index=False).mean(numeric_only=True).drop(columns='person')
    main3=libs[libs.dataset.isin(DS)].drop(columns='dataset').groupby(['stage','T','contrast'],as_index=False).mean(numeric_only=True);main3['dataset']='Main3'
    summary=pd.concat([libs,main3],ignore_index=True)
    ci=[];rng=np.random.default_rng(737301);metrics=['F1','odds','cond_top','rival_id','brier','b_mass','b_conc','nll']
    for (stage,contr),g in by[by['T']==1].groupby(['stage','contrast']):
        boot=[];pts=[]
        for ds in DS+(['KU'] if stage=='source_25K' else []):
            vals=g[g.dataset==ds][metrics].to_numpy();assert np.isfinite(vals).all() and len(vals) in (13,16,18,22,24,36,48)
            reps=vals[rng.integers(0,len(vals),(10000,len(vals)))].mean(axis=1)
            if ds in DS:boot.append(reps);pts.append(vals.mean(0))
            for j,m in enumerate(metrics):ci.append((stage,contr,ds,m,vals[:,j].mean(),*np.quantile(reps[:,j],[.025,.975]),int((vals[:,j]>0).sum()),len(vals)))
        for j,m in enumerate(metrics):
            gm=g[g.dataset.isin(DS)][m];ci.append((stage,contr,'Main3',m,np.mean(pts,axis=0)[j],*np.quantile(np.mean(boot,axis=0)[:,j],[.025,.975]),int((gm>0).sum()),len(gm)))
    for name,df in [('source_files.csv',pd.DataFrame(manifest,columns=['path','sha256','windows','people'])),('effects_by_person_seed.csv.gz',raw),('effects_by_person.csv.gz',by),('effects_by_class_dataset.csv',cl.groupby(group+['activity'],as_index=False).mean(numeric_only=True).drop(columns='person')),('summary.csv',summary),('intervals.csv',pd.DataFrame(ci,columns=['stage','contrast','dataset','metric','mean','q025','q975','n_positive','n_subjects']))]:
        df.to_csv(OUT/name,index=False,float_format='%.12g')
    print('inputs',len(manifest),'person/seed rows',len(raw),flush=True)
    print(summary.query("dataset=='Main3' and T==1")[['stage','contrast','F1','odds','cond_top','rival_id','brier','b_mass','b_conc','nll']].to_string(index=False))
if __name__=='__main__':main()
