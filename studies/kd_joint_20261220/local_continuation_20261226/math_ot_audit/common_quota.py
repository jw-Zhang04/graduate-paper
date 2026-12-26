"""Post-OT robustness: both predetermined reference learners supply one common quota to all mimic arms."""
import itertools
import numpy as np,pandas as pd
from scipy.special import softmax
import swap as s

def main():
    locked=pd.read_csv(s.OLD/'all_inputs_manifest.csv').set_index('relative_path').sha256.to_dict()
    hashes={};rows=[]
    for ds in s.DSET:
        for seed in s.SEEDS:
            for h in range(4):
                arr=s.read_case(ds,seed,h,hashes,locked);data=arr['body']
                for person in np.unique(data['person']):
                    take=data['person']==person;y=data['y'][take]; n=len(y)
                    for anchor in ('ls','direct'):
                        q=s.quota(data[anchor][take].argmax(1),6)
                        for mode in s.MODES:
                            rec=dict(dataset=ds,person=int(person),fold=h,seed=seed,anchor=anchor,mode=mode,windows=n)
                            for arm,f in [('s3','mimic'),('sd','capacity'),('s6','mimic')]:
                                scores=[]
                                for teacher in ('t3','t6'):
                                    z=arr[f][arm+teacher][take].astype(float)
                                    if mode=='prob':z=softmax(z,axis=1)
                                    lab,co,tight=s.solve(z,q)
                                    f1,_=s.f1(lab,y,6);lo,hi=s.tied_range(y,z,q,tight,co,lab)
                                    rec[arm+teacher]=f1
                                    rec[arm+teacher+'_gap']=co['dual_gap']
                                    rec[arm+teacher+'_tied']=co['ambiguous']
                                    rec[arm+teacher+'_lo']=lo;rec[arm+teacher+'_hi']=hi
                                    scores.append(f1)
                                rec['delta_'+arm]=scores[1]-scores[0]
                            rec['s6_minus_sd']=rec['delta_s6']-rec['delta_sd']
                            rec['s6_minus_s3']=rec['delta_s6']-rec['delta_s3']
                            rows.append(rec)
    df=pd.DataFrame(rows);assert len(df)==41*6*2*2
    metrics=['delta_s3','delta_sd','delta_s6','s6_minus_sd','s6_minus_s3'];out=[]
    for (ds,anchor,mode),g in df.groupby(['dataset','anchor','mode']):
        d=g.groupby('person')[metrics].mean()
        b=d.to_numpy()[np.random.default_rng(12262026).integers(len(d),size=(10000,len(d)))].mean(1)
        ci=np.quantile(b,[.025,.975],axis=0)
        for i,k in enumerate(d):
            out.append(dict(dataset=ds,anchor=anchor,mode=mode,metric=k,mean=d[k].mean(),lo=ci[0,i],hi=ci[1,i],people_pos=(d[k]>0).sum(),people=len(d),folds_pos=(g.groupby('fold')[k].mean()>0).sum(),seeds_pos=(g.groupby('seed')[k].mean()>0).sum()))
    s.write_csv(df,'common_quota_people.csv');t=pd.DataFrame(out);s.write_csv(t,'common_quota_summary.csv')
    print(t.query("mode=='logit'").round(4).to_string(index=False))
    print(6*len(df),'certified allocations; tied=',int(df.filter(regex='_tied$').sum().sum()),'max gap=',df.filter(regex='_gap$').max().max())
if __name__=='__main__':main()
