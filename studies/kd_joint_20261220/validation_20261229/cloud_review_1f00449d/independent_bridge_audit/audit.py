from pathlib import Path
from zipfile import ZipFile
import hashlib,io,json
import numpy as np,pandas as pd
BASE=Path(r'D:\Work\毕业论文')
DL=Path(r'C:\Users\ASUS\Downloads')
REVIEW=DL/'HAR_Review_1f00449d.zip'
OLD=DL/'HAR_Mechanism_eb088521_20261230.zip'
SCORE=BASE/'studies/kd_joint_20261220/validation_20261229/results/performance/scores_person_seed.csv.gz'
MOTE=BASE/'studies/kd_joint_20261220/selection/results/MOT/evaluation.csv.gz'
UCI=BASE/'data/UCI-HAR.zip'
OUT=Path(__file__).resolve().parent
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def put(df,n):df.to_csv(OUT/n,index=False)
def main():
    r=ZipFile(REVIEW);z=ZipFile(OLD)
    pairs=pd.read_csv(r.open('review/bridge_pairs.csv.gz'),compression='gzip')
    t=pd.read_csv(r.open('review/bridge_person.csv.gz'),compression='gzip')
    def read(n):return np.load(io.BytesIO(z.read(n)),allow_pickle=False)
    results=[];check=[];ties=0;allrows=0
    for ds in ['MOT','UCI']:
        if ds=='MOT':e=pd.read_csv(MOTE)[['person','y']]
        else:
            with ZipFile(UCI) as outer,ZipFile(io.BytesIO(outer.read('UCI HAR Dataset.zip'))) as inner:
                s=np.loadtxt(inner.open('UCI HAR Dataset/train/subject_train.txt'),dtype=int);y=np.loadtxt(inner.open('UCI HAR Dataset/train/y_train.txt'),dtype=int)-1
                e=pd.DataFrame({'person':s,'y':y})
        mapping={}
        for h in range(4):
            a=read(f'results/design/{ds}_{h}_31501.npz');mapping.update(dict.fromkeys(a['subject'],h))
        e=e[e.person.isin(mapping)].reset_index(drop=True);e['h']=e.person.map(mapping)
        for seed in range(31501,31507):
            base='results' if seed<=31502 else 'results/repeat'
            for h in range(4):
                a=read(f'{base}/design/{ds}_{h}_{seed}.npz');v=e[e.h==h]
                assert np.array_equal(v.person,a['subject']) and np.array_equal(v.y,a['y'])
                p=pairs[(pairs.ds==ds)&(pairs.h==h)].copy()
                i=v.index.get_indexer(p.left);j=v.index.get_indexer(p.right)
                assert min(i)>=0 and min(j)>=0
                assert np.array_equal(v.person.values[i],p.person) and np.array_equal(v.person.values[j],p.person) and np.array_equal(v.y.values[i],p.a) and np.array_equal(v.y.values[j],p.b)
                states={};u=np.arange(len(p))
                for arm in ['M3','P3','X3','A3','W3','LS10']+(['M6','P6','S3','S6','R3m6','R6m3'] if seed<=31502 else []):
                    logits=read(f'{base}/traces/{ds}_{h}_{seed}_{arm}.npz')['logits']
                    l=logits[i];rr=logits[j];a,b=p.a.values,p.b.values
                    lm=l[u,a]-l[u,b];rm=rr[u,b]-rr[u,a];ties+=((lm==0)|(rm==0)).sum();allrows+=len(p)
                    ok1=l.argmax(1)==a;ok2=rr.argmax(1)==b
                    st1=np.where(ok1,0,np.where(lm<0,1,2));st2=np.where(ok2,0,np.where(rm<0,1,2));states[arm]=(st1,st2)
                    check.append(p.assign(seed=seed,arm=arm,binAcc=.5*((lm>0).astype(float)+(rm>0)),multiAcc=.5*(ok1.astype(float)+ok2)).groupby(['ds','h','person','pair','close','seed','arm'])[['binAcc','multiAcc']].mean())
                for name,a0,a1 in [('R3m6-M3','M3','R3m6'),('M6-R6m3','R6m3','M6'),('M6-P6','P6','M6'),('M3-P3','P3','M3'),('S6-M6','M6','S6')] if seed<=31502 else []:
                    aa=states[a0];bb=states[a1];df=p[['ds','h','person','pair','close']].copy()
                    for x in range(3):
                        for y in range(3):
                            df[f'{x}{y}']=.5*((((aa[0]==x)&(bb[0]==y)).astype(float))+((aa[1]==x)&(bb[1]==y)))
                    df['seed']=seed;df['contrast']=name;results.append(df)
    assert ties==0
    cc=pd.concat(check);tt=t.set_index(cc.index.names)[['binAcc','multiAcc']];err=abs(cc-tt.loc[cc.index]).max().to_dict()
    assert max(err.values())<1e-12
    x=pd.concat(results);cols=[f'{a}{b}' for a in range(3) for b in range(3)]
    x=x[x.close].groupby(['ds','person','pair','seed','contrast'])[cols].mean().groupby(['ds','person','seed','contrast']).mean().groupby(['ds','person','contrast']).mean().unstack('contrast')
    mass=(x.xs('R3m6-M3',axis=1,level='contrast')+x.xs('M6-R6m3',axis=1,level='contrast'))/2
    summary=mass.groupby('ds').mean()*100
    summary['G_change']=summary['02']-summary['20']+summary['12']-summary['21']
    put(summary.reset_index(),'bridge_states_pp.csv')
    t['G']=t.binAcc-t.multiAcc
    metrics=['binAcc','multiAcc','G'];v=t[t.seed<=31502].set_index(['ds','h','person','pair','seed','close','arm'])[metrics].unstack('arm')
    cs={'mass_direct':{'M6':.5,'R6m3':-.5,'R3m6':.5,'M3':-.5},'prior_direct':{'M6':.5,'R3m6':-.5,'R6m3':.5,'M3':-.5},'mass_product':{'M6':1,'R3m6':-1,'R6m3':-1,'M3':1},'mass_PMS_inter':{'M6':1,'P6':-1,'M3':-1,'P3':1},'S6-M6':{'S6':1,'M6':-1}}
    rng=np.random.default_rng(98273);rows=[];seedrows=[];pairrows=[]
    for name,c in cs.items():
        d=sum(v.xs(a,axis=1,level='arm')*w for a,w in c.items())*100
        for scope in ['close','close-far']:
            h=d.xs(True,level='close')
            if scope=='close-far':h=(h-d.xs(False,level='close')).dropna()
            per=h.groupby(['ds','person','seed']).mean();person=per.groupby(['ds','person']).mean()
            for ds,pp in person.groupby('ds'):
                a=pp.to_numpy();bs=a[rng.integers(len(a),size=(20000,len(a)))].mean(1)
                for i,m in enumerate(metrics):rows.append([name,scope,ds,len(a),m,a[:,i].mean(),*np.quantile(bs[:,i],[.025,.975]),int((a[:,i]>1e-9).sum())])
            seedrows.append(per.groupby(['ds','seed']).mean().reset_index().assign(contrast=name,scope=scope))
            pairrows.append(h.groupby(['ds','pair']).mean().reset_index().assign(contrast=name,scope=scope))
    put(pd.DataFrame(rows,columns=['contrast','scope','ds','people','metric','mean_pp','lo95','hi95','positive_people']),'bridge_gap_pp.csv')
    put(pd.concat(seedrows),'bridge_gap_seeds_pp.csv');put(pd.concat(pairrows),'bridge_gap_pairs_pp.csv')
    a=pd.read_csv(SCORE);b=a.query('budget=="selected" and ds!="KU"').pivot(index=['ds','person','seed'],columns=['width','arm'],values='F1')
    q=pd.DataFrame({f'sP6-w{k}':b[1,'Prior6']-b[2,k] for k in b.columns.levels[1]})
    for w in [1,2]:q[f'axis{w}']=b[w,'Prior6']-b[w,'Prior3'];q[f'P6_Low{w}']=b[w,'Prior6']-b[w,'LowKD']
    q['axis_X_width']=q.axis1-q.axis2;q['P6_Low_X_width']=q.P6_Low1-q.P6_Low2
    s=q.groupby(level=['ds','person']).mean()
    werr=abs(s-pd.read_csv(r.open('review/width_person.csv')).set_index(['ds','person'])).max().max();assert werr<1e-12
    rows=[]
    def trim(x):
        n=int(.1*len(x));return np.mean(np.sort(x)[n:len(x)-n])
    for name in ['sP6-wKD','sP6-wLowKD','sP6-wPrior3','P6_Low1','axis1','axis_X_width','P6_Low_X_width']:
        mats={ds:g[name].to_numpy() for ds,g in s.groupby(level='ds')}
        arr=q[name].unstack('seed');a=arr.iloc[:,:3].mean(1);b=arr.iloc[:,3:].mean(1)
        rows.append([name,np.mean([x.mean() for x in mats.values()]),np.mean([np.median(x) for x in mats.values()]),np.mean([trim(x) for x in mats.values()]),sum(s[name]>1e-9),sum((arr>1e-9).all(axis=1)),sum((arr<-1e-9).all(axis=1)),sum((a>1e-9)&(b>1e-9)),sum((a<-1e-9)&(b<-1e-9))])
    put(pd.DataFrame(rows,columns=['contrast','equal_lib_mean','equal_lib_median','equal_lib_trim10','people_positive','all6_positive','all6_negative','both_seed_blocks_positive','both_seed_blocks_negative']),'width_robust_pp.csv')
    receipt={'ties_exact':int(ties),'pair_arm_seed_rows':int(allrows),'bridge_replay_error':err,'width_replay_error':float(werr),'input_sha256':{str(p):sha(p) for p in [REVIEW,OLD,SCORE,MOTE,UCI]},'bootstrap':{'seed':98273,'person_draws':20000,'conditional_on_fitted_models':True}}
    (OUT/'receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False),encoding='utf-8')
    print(summary,receipt)
if __name__=='__main__':main()
