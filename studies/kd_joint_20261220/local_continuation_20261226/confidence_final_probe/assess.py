#!/usr/bin/env python3
"""One confidence-only frozen offline selective-risk check. No fitting, no signal reads."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import hashlib,io,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import softmax,log_softmax
HERE=Path(__file__).resolve().parent;OUT=HERE/'outputs'
PREV=HERE.parent/'robustness_frozen_probe'/'outputs'/'clean'
ZIP=next((Path.home()/'Downloads').glob('HAR_OAID*480*zip'))
PREFIX='mechanism_method_research/results/'
EXPECTED='cf83ff978538eb9bb11de1fead99e7c57958d959c7e38dfd9944169563f4a2f8'
SEEDS=(9101,9102,9103,9201,9202,9203)
ARMS=('CE','LS10','KD6','DoseKD3','DoseKD6','AuxRaw','OAID','AuxShuffle','AuxPhysics','Aux3')
CANDS=('OAID','AuxPhysics')
UP={1,5,6,7,8,11,14,15,16,17,19,21,22,23,25,26,27}
METRICS=('risk80','risk100','select_gain','F1','risk_reject','NLL','NLLmacro','Brier','ECE15','mean_confidence')
LOW={'risk80','risk100','risk_reject','NLL','NLLmacro','Brier','ECE15'}
def sha(x):
    if isinstance(x,Path):
        with x.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    return hashlib.sha256(x).hexdigest()
def putjson(path,q):
    with path.open('x',encoding='utf-8') as f:json.dump(q,f,indent=2,ensure_ascii=False,default=lambda v:v.item())
def putcsv(d,path):
    assert not path.exists()
    d.to_csv(path,index=False,float_format='%.12g')
def ece(cf,ok,bins):
    b=np.minimum((cf*bins).astype(int),bins-1)
    return sum(abs(np.sum(cf[b==j]-ok[b==j])) for j in range(bins))/len(ok)
def model_metrics(z):
    assert z.shape[1]==6 and np.isfinite(z).all()
    lp=log_softmax(z.astype(np.float64),axis=1)
    prob=np.exp(lp)
    pred=z.argmax(1);conf=prob[np.arange(len(z)),pred]
    np.testing.assert_allclose(prob.sum(1),1,atol=1e-12)
    assert ((conf>=1/6-1e-12)&(conf<=1+1e-12)).all()
    return pred,conf,lp,prob
def read_all():
    assert sha(ZIP)==EXPECTED
    rows=[];classes=[];audits=[];keys={};held_folds={};ds_counts={}
    (OUT/'accepted').mkdir()
    with zipfile.ZipFile(ZIP) as pkg:
        for ds in ('UCI','MOT'):
            expected=UP if ds=='UCI' else set(range(1,25));total=5902 if ds=='UCI' else 10709
            ds_counts[ds]=dict(people=len(expected),windows=total)
            seen=set();rowset=set()
            for h in range(4):
                name=f'{ds}_h{h}';t=pkg.read(PREFIX+name+'_targets.npz')
                meta=json.loads(pkg.read(PREFIX+name+'_meta.json'))
                assert meta['cache_sha256']==sha(t)
                assert set(meta['train_people']).isdisjoint(meta['held_people'])
                assert set(meta['train_people'])|set(meta['held_people'])==expected
                assert not seen.intersection(meta['held_people']);seen.update(meta['held_people'])
                with np.load(io.BytesIO(t),allow_pickle=False) as trg:
                    that={k:trg[k] for k in ('held_rows','held_y','held_people')}
                assert np.unique(that['held_rows']).size==len(that['held_rows'])
                assert not rowset.intersection(that['held_rows']);rowset.update(that['held_rows'])
                assert set(that['held_people'])==set(meta['held_people'])
                held_folds[ds,h]=sorted(set(meta['held_people']))
                for s in SEEDS:
                    run=f'{name}_s{s}';data=pkg.read(PREFIX+run+'.npz')
                    end=json.loads(pkg.read(PREFIX+run+'_done.json'))
                    assert end['predict_sha']==sha(data) and end['source_target_sha']==sha(t) and end['ds']==ds and end['h']==h and end['seed']==s and end['steps']==600 and tuple(end['arms'])==ARMS
                    with np.load(io.BytesIO(data),allow_pickle=False) as x,np.load(PREV/f'{run}.npz',allow_pickle=False) as clean:
                        y=x['y'];person=x['person'];row=x['row'];fold=x['fold']
                        assert np.all(fold==h) and tuple(sorted(set(person)))==tuple(held_folds[ds,h])
                        for k,mt in [('row','held_rows'),('y','held_y'),('person','held_people')]:
                            np.testing.assert_array_equal(x[k],that[mt]);np.testing.assert_array_equal(x[k],clean[k])
                        np.testing.assert_array_equal(fold,clean['fold'])
                        assert len(row)==len(np.unique(row))
                        for who in np.unique(person):
                            mask=person==who
                            np.testing.assert_array_equal(keys.setdefault((ds,int(who)),np.c_[row[mask],y[mask],fold[mask]]),np.c_[row[mask],y[mask],fold[mask]])
                        predarr=np.empty((len(ARMS),len(row)),np.uint8);accepted=np.zeros_like(predarr,dtype=bool);scores=np.empty_like(predarr,dtype=np.float64)
                        for i,a in enumerate(ARMS):
                            zz=x[a];pred,conf,lp,q=model_metrics(zz)
                            np.testing.assert_array_equal(pred,clean['pred'][i])
                            predarr[i]=pred;scores[i]=conf
                            for who in np.unique(person):
                                ids=np.flatnonzero(person==who);n=len(ids);k=(4*n+4)//5 # ceil(4*n/5), not an imprecise float.
                                # Selection uses only original row identity and confidence, never truth.
                                idx=ids[np.lexsort((row[ids],-conf[ids]))];keep=idx[:k];reject=idx[k:]
                                assert len(keep)==k and len(reject)>0 and np.min(conf[keep])>=np.max(conf[reject])
                                accepted[i,keep]=True
                                # Truth only below this line.
                                lab=y[ids];hp=pred[ids];ok=lab==hp;assert set(lab)==set(range(6))
                                ok_keep=pred[keep]==y[keep];ok_rej=pred[reject]==y[reject]
                                full=100*(1-ok.mean());risk=100*(1-ok_keep.mean());rj=100*(1-ok_rej.mean())
                                np.testing.assert_allclose(full,(k*risk+len(reject)*rj)/n,atol=1e-12)
                                cm=np.bincount(6*lab+hp,minlength=36).reshape(6,6)
                                f=200*cm.diagonal()/(cm.sum(0)+cm.sum(1))
                                nll=-lp[ids,lab];bv=np.square(q[ids]-np.eye(6)[lab]).sum(1)
                                nwrong=np.count_nonzero(~ok)
                                # Historical ECE10 only for audit of old metric; 15-bin ECE is the stated descriptor.
                                prob32=softmax(zz[ids],axis=1);oldcf=prob32.max(1)
                                oldlp=log_softmax(zz[ids],axis=1);oldnll=-oldlp[np.arange(n),lab]
                                ties=int((conf[ids]==conf[keep[-1]]).sum());split_tie=bool(conf[keep[-1]]==conf[reject[0]])
                                base=dict(ds=ds,fold=h,seed=s,person=int(who),arm=a,n=n,k=k)
                                rows.append(dict(**base,coverage=100*k/n,risk80=risk,risk100=full,risk_reject=rj,n_error80=int(np.count_nonzero(~ok_keep)),n_error100=int(nwrong),n_error_reject=int(np.count_nonzero(~ok_rej)),
                                    select_gain=full-risk,error_removed_pct=(100*np.count_nonzero(~ok_rej)/nwrong if nwrong else None),
                                    F1=f.mean(),dynamic=f[:3 if ds=='UCI' else 4].mean(),static=f[3 if ds=='UCI' else 4:].mean(),
                                    NLL=float(nll.mean()),NLLmacro=float(np.mean([nll[lab==c].mean() for c in range(6)])),Brier=float(bv.mean()),ECE15=ece(conf[ids],ok,15),mean_confidence=float(conf[ids].mean()),
                                    historical_NLL=float(oldnll.mean()),historical_NLLmacro=float(np.mean([oldnll[lab==c].mean() for c in range(6)])),historical_ECE10=ece(oldcf,ok,10),
                                    min_accepted_confidence=float(conf[keep[-1]]),max_rejected_confidence=float(conf[reject[0]]),boundary_ties=ties,boundary_split_tie=split_tie))
                                for c in range(6):
                                    nc=int(np.count_nonzero(lab==c));kc=int(np.count_nonzero(y[keep]==c))
                                    ec=int(np.count_nonzero((pred[keep]!=y[keep])&(y[keep]==c)))
                                    classes.append(dict(**base,category=c,n_class=nc,n_accept=kc,n_accepted_wrong=ec,coverage=100*kc/nc))
                        assert np.all(accepted.sum(1)==accepted.sum(1)[0])
                    dest=OUT/'accepted'/f'{run}.npz'
                    with dest.open('xb') as f:np.savez_compressed(f,row=row,person=person,y=y,fold=fold,arms=np.array(ARMS),conf=scores,pred=predarr,accept=accepted)
                    audits.append(dict(ds=ds,fold=h,seed=s,predict_sha256=sha(data),target_sha256=sha(t),accept_archive_sha256=sha(dest),windows=len(row),models=10))
                print('verified',name,'six seeds',len(that['held_rows']),flush=True)
            assert seen==expected and len(rowset)==total
    d=pd.DataFrame(rows);c=pd.DataFrame(classes);a=pd.DataFrame(audits)
    assert len(d)==2460 and len(c)==14760 and len(a)==48 and d.groupby(['ds','person','seed']).coverage.nunique().max()==1
    assert d.coverage.min()>=80 and (d.coverage-80<100/d.n+1e-10).all()
    putcsv(d,OUT/'people.csv');putcsv(c,OUT/'class_coverage.csv');putcsv(a,OUT/'identity_audit.csv')
    putjson(OUT/'provenance.json',dict(archive_sha256=EXPECTED,protocol_sha256=sha(HERE/'01_FROZEN_PROTOCOL.md'),models=480,window_model_predictions=int(sum(a.windows*a.models)),ds=ds_counts,fold_person_meta={f'{ds}_{h}':v for (ds,h),v in held_folds.items()},numpy=np.__version__,pandas=pd.__version__,prior_clean_label_archive_verified=True))
    return d,c
def boot(p,s):
    rng=np.random.default_rng([20261226,p,s])
    return rng.multinomial(p,np.full(p,1/p),size=20000)/p,rng.multinomial(s,np.full(s,1/s),size=20000)/s
def stats(x,b,folds):
    wp,ws=b;cross=np.einsum('bi,ij,bj->b',wp,x,ws,optimize=True)
    q=np.quantile(cross,[.00625,.025,.975,.99375]);f=np.quantile(wp@x.mean(1),[.025,.975])
    return dict(benefit=x.mean(),lo98_75=q[0],lo95=q[1],hi95=q[2],hi98_75=q[3],lo_people95=f[0],hi_people95=f[1],people_total=x.shape[0],people_positive=int((x.mean(1)>0).sum()),seeds_positive=int((x.mean(0)>0).sum()),folds_positive=int(sum(x[folds==h].mean()>0 for h in range(4))))
def compare(d,c):
    allmeans=[];compare=[];seedwise=[];foldwise=[]
    for ds in ('UCI','MOT'):
        g=d[d.ds==ds];people=sorted(g.person.unique());n=len(people);b=boot(n,6)
        folds=g[['person','fold']].drop_duplicates().sort_values('person').fold.to_numpy()
        m={x:g.pivot(index='person',columns=['arm','seed'],values=x) for x in METRICS}
        for a in ARMS:
            f=g[g.arm==a];base=dict(ds=ds,arm=a)
            means=f.select_dtypes(include='number').mean()
            allmeans.append(dict(**base,**{k:float(means[k]) for k in ('coverage','risk80','risk100','risk_reject','select_gain','error_removed_pct','F1','dynamic','static','NLL','NLLmacro','Brier','ECE15','historical_ECE10','mean_confidence')},min_coverage=f.coverage.min(),max_coverage=f.coverage.max(),boundary_split_ties=int(f.boundary_split_tie.sum())))
            for ctr in (ARMS if a in CANDS else ('LS10',)):
                if a==ctr:continue
                for x in METRICS:
                    p=m[x][a].reindex(index=people,columns=list(SEEDS)).to_numpy()
                    q=m[x][ctr].reindex(index=people,columns=list(SEEDS)).to_numpy()
                    assert p.shape==q.shape==(n,6) and np.isfinite(p).all() and np.isfinite(q).all()
                    z=q-p if x in LOW else p-q
                    rec=dict(ds=ds,arm=a,control=ctr,metric=x)
                    compare.append(dict(**rec,**stats(z,b,folds)))
                    for i,seed in enumerate(SEEDS):seedwise.append(dict(**rec,seed=seed,benefit=z[:,i].mean()))
                    for h in range(4):foldwise.append(dict(**rec,fold=h,benefit=z[folds==h].mean()))
    s=pd.DataFrame(allmeans);v=pd.DataFrame(compare);putcsv(s,OUT/'summary.csv');putcsv(v,OUT/'comparisons.csv')
    putcsv(pd.DataFrame(seedwise),OUT/'seed_differences.csv');putcsv(pd.DataFrame(foldwise),OUT/'fold_differences.csv')
    cc=c.groupby(['ds','arm','category']).agg(coverage=('coverage','mean'),accepted=('n_accept','sum'),windows=('n_class','sum'),errors_among_accepted=('n_accepted_wrong','sum')).reset_index()
    putcsv(cc,OUT/'class_coverage_summary.csv')
    def get(ds,a,control,metric):
        return v[(v.ds==ds)&(v.arm==a)&(v.control==control)&(v.metric==metric)].iloc[0]
    decision=[]
    for a in CANDS:
        clean=all(get(ds,a,'LS10','F1').lo98_75>-1 for ds in ('UCI','MOT'))
        ls=[];unique=[];select=[]
        for ds,other in [('UCI','MOT'),('MOT','UCI')]:
            row=get(ds,a,'LS10','risk80');alt=get(other,a,'LS10','risk80')
            if row.benefit>=1 and row.lo98_75>0 and alt.lo98_75>-1:ls.append(ds)
            if a=='OAID':
                if all(get(ds,a,ctr,'risk80').lo98_75>0 for ctr in ('AuxRaw','AuxShuffle','AuxPhysics','Aux3')):unique.append(ds)
                if get(ds,a,'LS10','select_gain').lo95>0:select.append(ds)
            else:unique.append(ds);select.append(ds)
        qualifying=[] if not clean else sorted(set(ls)&set(unique)&set(select))
        decision.append(dict(arm=a,clean_noninferiority=bool(clean),datasets_passing_LS_primary=ls,datasets_passing_controls=unique,datasets_passing_extra_selection=select,qualifying_datasets=qualifying,qualified=bool(qualifying)))
    putjson(OUT/'decision.json',decision)
    print(json.dumps(decision,indent=2))
    print(s[['ds','arm','coverage','risk100','risk80','select_gain','risk_reject','F1','NLL','NLLmacro','Brier','ECE15']].round(4).to_string(index=False))
    print(v[(v.arm.isin(CANDS))&(v.control=='LS10')&(v.metric.isin(['risk80','risk100','select_gain','F1']))][['ds','arm','metric','benefit','lo98_75','hi98_75','lo95','hi95','people_positive','seeds_positive','folds_positive']].round(4).to_string(index=False))
def main():
    OUT.mkdir();d,c=read_all();compare(d,c)
if __name__=='__main__':main()

