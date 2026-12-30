"""Argmax/rank-only complementary audit. No probabilities, calibration or fitting."""
import itertools
import numpy as np
import pandas as pd
from decision_factors import OUT,V,ROOT,DS,SEEDS
def f1(y,p,K):
    M=np.bincount(y*K+p,minlength=K*K).reshape(K,K);d=M.sum(0)+M.sum(1)
    assert (M.sum(1)>0).all()
    return (200*M.diagonal()/d).mean()
def parts(z,y):
    idx=np.arange(len(y));ztrue=z[idx,y];ix=np.arange(z.shape[1]);r=1+((z>ztrue[:,None])|((z==ztrue[:,None])&(ix[None,:]<y[:,None]))).sum(1)
    other=z.astype(float);other[idx,y]=-np.inf;j=other.argmax(1);assert np.all((r==1)==(z.argmax(1)==y))
    return r,j
def main():
    rows=[];manifest=pd.read_csv(OUT/'source_files.csv')
    for f in manifest.path:
        path=ROOT/f
        if path.name=='all_source_validation_logits.npz':
            ds,tr,va,sd=path.parent.name.split('_');h=int(va[1:]);seed=int(sd[1:]);stage='source_25K'
            pairs=[('S6','M6','S6-M6'),('S6','P3','S6-P3'),('M6','P6','M6-P6')]
        else:
            ds,h,seed,steps,width=path.stem.split('_');stage='fixed_'+steps+'_'+width
            pairs=([('Prior6','Prior3','Prior6-Prior3'),('Prior6','LS10','Prior6-LS10')]+[('Prior6',f'Rot{k}','Prior6-RotMean') for k in range(1,4 if ds=='WISDM' else 5)]) if width=='w1' else [('SFixed6','Prior3','S6-P3'),('SFixed6','Prior6','S6-P6'),('Prior3','LS10','P3-LS10')]
        with np.load(path,allow_pickle=False) as z:
            y=z['y'];people=z['person'];K=int(y.max()+1)
            for cand,base,label in pairs:
                ra,ja=parts(z[base],y);rb,jb=parts(z[cand],y)
                for person in np.unique(people):
                    i=people==person; a,ja1,b,jb1=ra[i],ja[i],rb[i],jb[i];Y=y[i]
                    pred=[np.where(r==1,Y,j) for r,j in [(a,ja1),(b,ja1),(a,jb1),(b,jb1)]]
                    F00,F10,F01,F11=[f1(Y,p,K) for p in pred]
                    obs=F11-F00; gate=((F10-F00)+(F11-F01))/2; rid=((F01-F00)+(F11-F10))/2
                    assert abs(gate+rid-obs)<1e-10
                    wr=(a>1)&(b>1); pct=lambda mask:100*mask.mean()
                    rec=dict(F1=obs,actual_correct_gate=gate,actual_wrong_identity=rid,
                        repair2=pct((a==2)&(b==1)),repair3plus=pct((a>=3)&(b==1)),
                        damage2=pct((a==1)&(b==2)),damage3plus=pct((a==1)&(b>=3)),
                        joint_wrong=pct(wr),joint_wrong_switch=pct(wr&(ja1!=jb1)),
                        joint_wrong_rank_improve=pct(wr&(b<a)),joint_wrong_rank_worsen=pct(wr&(b>a)),
                        joint_wrong_rank_stable=pct(wr&(b==a)),acc=pct(b==1)-pct(a==1))
                    assert abs(rec['repair2']+rec['repair3plus']-rec['damage2']-rec['damage3plus']-rec['acc'])<1e-10
                    rows.append(dict(stage=stage,dataset=ds,fold=int(h),seed=int(seed),person=int(person),contrast=label,base=base,**rec))
    raw=pd.DataFrame(rows); group=['stage','contrast','dataset','person']; num=raw.columns[7:].tolist()
    by=raw.groupby(group+['seed'])[num].mean().groupby(group).mean().reset_index()
    lib=by.groupby(group[:3])[num].mean().reset_index()
    m3=lib[lib.dataset.isin(DS)].groupby(group[:2])[num].mean().reset_index();m3['dataset']='Main3'
    all_s=pd.concat([lib,m3]);prior=pd.read_csv(OUT/'summary.csv');j=all_s.merge(prior[prior['T']==1][group[:3]+['F1','acc']],on=group[:3],validate='one_to_one');assert abs(j.F1_x-j.F1_y).max()<1e-9 and abs(j.acc_x-j.acc_y).max()<1e-9
    by.to_csv(OUT/'rank_flow_person.csv.gz',index=False,float_format='%.12g');all_s.to_csv(OUT/'rank_flow_summary.csv',index=False,float_format='%.12g')
    print(m3.to_string(index=False,float_format=lambda x:f'{x:.4f}'))
if __name__=='__main__':main()
