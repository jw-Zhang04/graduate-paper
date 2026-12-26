"""Exploratory follow-up: fixed action strata. Raw-panel assertions and definitions in audit.py."""
from pathlib import Path
import numpy as np, pandas as pd
import audit as a
FAMS={'UCI':{'dynamic':[0,1,2],'static':[3,4,5],'sit_stand':[3,4],'lying':[5]},
      'MOT':{'dynamic':[0,1,2,3],'static':[4,5]}}
MET=['share_within_energy','gain_s3','gain_sd','gain_s6','gain_s6_minus_sd']
def main():
    rows=[]; summaries=[]
    for ds in FAMS:
        people,_=a.getrows(ds)
        for strata,classes in FAMS[ds].items():
            for weighting in ('window','class'):
                allv=[]
                for uid,rec in people.items():
                    v,m,y=rec['v'],rec['means'],rec['y']; u=v-m[:,:,y]; take=np.isin(y,classes)
                    weights=((np.ones(len(y))/len(y)) if weighting=='window' else 1./(6*np.bincount(y)[y]))
                    def calc(keep):return a.moments(u[:,:,keep,:],weights[keep],'cross')
                    Q=calc(take); Qall=calc(np.ones(len(y),bool))
                    vec=[Qall[0,0],Q[0,0],*(2*Q[0,j]-Q[j,j] for j in range(1,4))]
                    rows.append(dict(dataset=ds,stratum=strata,weighting=weighting,person=uid,fold=rec['fold'],windows=int(take.sum()),tt_all=vec[0],tt_stratum=vec[1],gainnum_s3=vec[2],gainnum_sd=vec[3],gainnum_s6=vec[4]))
                    allv.append(vec)
                B=np.stack(allv); n=len(B); b=B[np.random.default_rng(20261226).integers(n,size=(10000,n))].mean(1)
                def fx(z):
                    assert np.all(z[...,1]>0) and np.all(z[...,0]>0)
                    return np.stack([z[...,1]/z[...,0],*(z[...,j]/z[...,1] for j in (2,3,4)),(z[...,4]-z[...,3])/z[...,1]],axis=-1)
                point=fx(B.mean(0)); intervals=np.quantile(fx(b),[.025,.975],axis=0)
                for k,m in enumerate(MET):
                    summaries.append(dict(dataset=ds,stratum=strata,weighting=weighting,metric=m,value=point[k],lo=intervals[0,k],hi=intervals[1,k]))
    p=pd.DataFrame(rows);t=pd.DataFrame(summaries);a.safe_csv(p,'strata_people.csv');a.safe_csv(t,'strata_summary.csv')
    print(t.query("weighting=='window' and metric in ['share_within_energy','gain_s3','gain_s6_minus_sd']").round(3).to_string(index=False))
if __name__=='__main__':main()