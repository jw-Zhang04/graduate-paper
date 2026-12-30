#!/usr/bin/env python3
"""Independent confidence selection, accepted-risk/count, source metrics and paired CI verification."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import hashlib,io,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;OUT=HERE/'outputs'
ZIP=next((Path.home()/'Downloads').glob('HAR_OAID*480*zip'));PREFIX='mechanism_method_research/results/'
SEEDS=(9101,9102,9103,9201,9202,9203);ARMS=('CE','LS10','KD6','DoseKD3','DoseKD6','AuxRaw','OAID','AuxShuffle','AuxPhysics','Aux3')
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    d=pd.read_csv(OUT/'people.csv');lookup=d.set_index(['ds','fold','seed','person','arm'])
    classdf=pd.read_csv(OUT/'class_coverage.csv').set_index(['ds','fold','seed','person','arm','category'])
    a=pd.read_csv(OUT/'identity_audit.csv').set_index(['ds','fold','seed'])
    ncheck=0;npred=0;maxscore=0.;maxrisk=0.;classcheck=0;qcols=['risk80','risk100','select_gain','F1']
    with zipfile.ZipFile(ZIP) as z:
        for ds in ('UCI','MOT'):
            for h in range(4):
                for seed in SEEDS:
                    name=f'{ds}_h{h}_s{seed}';p=OUT/'accepted'/f'{name}.npz';b=z.read(PREFIX+name+'.npz');ar=a.loc[(ds,h,seed)]
                    assert sha(p)==ar.accept_archive_sha256 and hashlib.sha256(b).hexdigest()==ar.predict_sha256
                    with np.load(p,allow_pickle=False) as x,np.load(io.BytesIO(b),allow_pickle=False) as orig:
                        for k in ('row','person','y','fold'):np.testing.assert_array_equal(x[k],orig[k])
                        assert tuple(x['arms'])==ARMS
                        row=x['row'];person=x['person'];y=x['y'];conf=x['conf'];pred0=x['pred'];accepted=x['accept']
                        for i,arm in enumerate(ARMS):
                            logit=orig[arm].astype(float)
                            ex=np.exp(logit-logit.max(1,keepdims=True));q=ex/ex.sum(1,keepdims=True);score=q.max(1);pred=q.argmax(1)
                            np.testing.assert_array_equal(pred,pred0[i]);err=float(abs(score-conf[i]).max());assert err<1e-14;maxscore=max(maxscore,err)
                            npred+=len(y)
                            for who in np.unique(person):
                                ids=np.flatnonzero(person==who);n=len(ids);k=(4*n+4)//5
                                # Independent Python sorting of manually reconstructed confidence.
                                order=sorted(ids.tolist(),key=lambda j:(-float(score[j]),int(row[j])))
                                chosen=np.array(order[:k]);want=np.zeros(len(y),bool);want[chosen]=True
                                np.testing.assert_array_equal(want[ids],accepted[i,ids])
                                keep=ids[accepted[i,ids]];rej=ids[~accepted[i,ids]]
                                assert len(keep)==k
                                rec=lookup.loc[(ds,h,seed,int(who),arm)]
                                ew=int(np.count_nonzero(pred[keep]!=y[keep]));et=int(np.count_nonzero(pred[ids]!=y[ids]));er=int(np.count_nonzero(pred[rej]!=y[rej]))
                                assert rec.n_error80==ew and rec.n_error100==et==ew+er and rec.n_error_reject==er
                                r80=100*ew/k;r100=100*et/n
                                diff=max(abs(r80-rec.risk80),abs(r100-rec.risk100),abs((r100-r80)-rec.select_gain));assert diff<1e-8;maxrisk=max(maxrisk,diff)
                                for cat in range(6):
                                    r=classdf.loc[(ds,h,seed,int(who),arm,cat)]
                                    ct=np.count_nonzero(y[ids]==cat);ck=np.count_nonzero(y[keep]==cat);ce=np.count_nonzero((y[keep]==cat)&(pred[keep]!=y[keep]))
                                    assert ct==r.n_class and ck==r.n_accept and ce==r.n_accepted_wrong
                                    classcheck+=1
                                ncheck+=1
        old=pd.read_csv(io.BytesIO(z.read(PREFIX+'all_scores.csv')))
    assert ncheck==2460 and npred==16611*6*10 and classcheck==14760
    now=d.groupby(['ds','arm'])[['F1','dynamic','static','risk100','historical_NLL','historical_NLLmacro','historical_ECE10']].mean().sort_index()
    old=old[old.phase=='pooled'].set_index(['ds','arm']).sort_index()
    legacy={'F1':float(abs(now.F1-old.F1).max()),'dynamic':float(abs(now.dynamic-old.dynamic).max()),'static':float(abs(now.static-old.static).max()),'acc':float(abs(100-now.risk100-old.acc).max()),'NLL':float(abs(now.historical_NLL-old.NLL).max()),'NLLmacro':float(abs(now.historical_NLLmacro-old.NLLmacro).max()),'ECE10':float(abs(now.historical_ECE10-old.ECE).max())}
    assert max(legacy.values())<1e-7,legacy
    v=pd.read_csv(OUT/'comparisons.csv');bootstrapcheck=[]
    for ds in ('UCI','MOT'):
        g=d[d.ds==ds].pivot(index=['person','seed'],columns='arm',values='risk80')
        n=g.index.get_level_values('person').nunique();rng=np.random.default_rng([20261226,n,6])
        wp=rng.multinomial(n,np.full(n,1/n),size=20000);ws=rng.multinomial(6,np.full(6,1/6),size=20000)
        ip=np.array([np.repeat(np.arange(n),c) for c in wp]);js=np.array([np.repeat(np.arange(6),c) for c in ws])
        for arm in ('OAID','AuxPhysics'):
            delta=(g.LS10-g[arm]).to_numpy().reshape(n,6)
            values=delta[ip[:,:,None],js[:,None,:]].mean((1,2));qs=np.quantile(values,[.00625,.025,.975,.99375])
            r=v[(v.ds==ds)&(v.arm==arm)&(v.control=='LS10')&(v.metric=='risk80')].iloc[0]
            maxgap=float(abs(np.r_[delta.mean(),qs]-np.array([r.benefit,r.lo98_75,r.lo95,r.hi95,r.hi98_75])).max());assert maxgap<1e-8
            bootstrapcheck.append(dict(ds=ds,arm=arm,max_abs_error=maxgap))
    report=dict(verified_person_seed_arm=ncheck,window_model_confidences=npred,checked_class_cells=classcheck,max_manual_softmax_error=maxscore,max_accepted_risk_error=maxrisk,old_clean_score_error=legacy,primary_bootstrap=bootstrapcheck)
    with (OUT/'verification.json').open('x',encoding='utf-8') as f:json.dump(report,f,indent=2)
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()

