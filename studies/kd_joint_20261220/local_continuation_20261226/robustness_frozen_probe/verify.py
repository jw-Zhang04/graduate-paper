#!/usr/bin/env python3
"""Independent recomputation from per-window predicted labels, original clean table, and explicit paired bootstrap."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='2'
import io,json,zipfile
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).resolve().parent;OUT=HERE/'outputs'
SEEDS=(9101,9102,9103,9201,9202,9203)
ARMS=('CE','LS10','KD6','DoseKD3','DoseKD6','AuxRaw','OAID','AuxShuffle','AuxPhysics','Aux3')
KEY=['ds','person','fold','seed','arm','angle','axis','sign']
def main():
    d=pd.read_csv(OUT/'person_scores.csv.gz');r=d.set_index(KEY).sort_index()
    all_max=0.;cells=0;windows=0
    for ds in ('UCI','MOT'):
        for h in range(4):
            for s in SEEDS:
                with np.load(OUT/'rotated'/f'{ds}_h{h}_s{s}.npz',allow_pickle=False) as z:
                    person=z['person'];y=z['y'];pred=z['pred']
                    angles=z['angle'];axes=z['axis'];sign=z['sign']
                    windows+=np.prod(pred.shape)
                    for p in np.unique(person):
                        mask=person==p;lab=y[mask]
                        for i,a in enumerate(ARMS):
                            for j,(ang,ax,sgn) in enumerate(zip(angles,axes,sign)):
                                hat=pred[i,j,mask]
                                fs=[200*np.count_nonzero((lab==c)&(hat==c))/(np.count_nonzero(lab==c)+np.count_nonzero(hat==c)) for c in range(6)]
                                q=r.loc[(ds,p,h,s,a,ang,ax,sgn)]
                                vals=[q[f'F1_class{c}'] for c in range(6)];maxerr=max(abs(np.array(vals)-fs).max(),abs(q.macro-np.mean(fs)))
                                assert maxerr<1e-9
                                cells+=1;all_max=max(all_max,maxerr)
    assert cells==41*6*10*13 and windows==16611*6*10*13
    # Match original pooled 480 clean table, independently from new canonical label archive.
    source=next((Path.home()/'Downloads').glob('HAR_OAID*480*zip'))
    with zipfile.ZipFile(source) as z:
        old=pd.read_csv(io.BytesIO(z.read('mechanism_method_research/results/all_scores.csv')))
    old=old[old.phase=='pooled'].set_index(['ds','arm']).sort_index()
    now=d[d.angle==0].groupby(['ds','arm'])[['macro','dynamic','static','acc']].mean().sort_index()
    clean_err=max(float(abs(now[k]-old[ref]).max()) for k,ref in [('macro','F1'),('dynamic','dynamic'),('static','static'),('acc','acc')])
    assert clean_err<1e-7,clean_err
    # Check exact primary contrast means/intervals via explicit sample-index arrays (not einsum).
    s=pd.read_csv(OUT/'summary.csv');out=[]
    for ds in ('UCI','MOT'):
        a=d[(d.ds==ds)&(d.angle.isin([0,20]))]
        m=a.groupby(['person','seed','arm','angle']).macro.mean().unstack(['arm','angle'])
        people=np.sort(a.person.unique());assert list(m.index.get_level_values(0).unique())==list(people)
        p=len(people);n=len(SEEDS);rng=np.random.default_rng([20261226,p,n])
        wp=rng.multinomial(p,np.full(p,1/p),size=20000)
        ws=rng.multinomial(n,np.full(n,1/n),size=20000)
        ip=np.array([np.repeat(np.arange(p),v) for v in wp]);js=np.array([np.repeat(np.arange(n),v) for v in ws])
        for arm in ('OAID','AuxPhysics'):
            delta=(m[arm,20]-m[arm,0]-m['LS10',20]+m['LS10',0]).to_numpy().reshape(p,n)
            v=delta[ip[:,:,None],js[:,None,:]].mean((1,2));quant=np.quantile(v,[.00625,.025,.975,.99375])
            row=s[(s.ds==ds)&(s.angle==20)&(s.arm==arm)&(s.metric=='macro')].iloc[0]
            ref=np.array([row.robust_vs_LS_mean,row.robust_vs_LS_lo98_75,row.robust_vs_LS_lo95,row.robust_vs_LS_hi95,row.robust_vs_LS_hi98_75])
            gap=float(abs(np.r_[delta.mean(),quant]-ref).max());assert gap<1e-10
            out.append(dict(ds=ds,arm=arm,interval_max_difference=gap))
    audit=dict(person_seed_arm_condition_cells=cells,all_class_F1_checked=cells*6,window_model_condition_predictions=int(windows),max_person_F1_error=all_max,max_old_clean_score_error=clean_err,primary_bootstrap=out)
    print(json.dumps(audit,indent=2));(OUT/'verification.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
if __name__=='__main__':main()

