"""Run after train.py. Conditional, paired, source-only summaries."""
from prepare import *
from scipy.stats import rankdata
from scipy.special import logsumexp,softmax
from itertools import combinations
runs=OUT/'runs'
main=['AICOS','MOT','WISDM']
seeds=[36101,36102]
contrasts=[('Plus','Minus'),('P6','P3'),('M6','P6'),('M3','P3'),('M6','M3')]
def stat(z,y):
    k=z.shape[1]; pred=z.argmax(1)
    mat=np.bincount(y*k+pred,minlength=k*k).reshape(k,k)
    return dict(F1=np.mean(200*mat.diagonal()/(mat.sum(1)+mat.sum(0))),
                acc=100*np.mean(pred==y),NLL=np.mean(logsumexp(z,1)-z[np.arange(len(y)),y]),
                Brier=np.mean(np.sum((softmax(z,axis=1)-np.eye(k)[y])**2,axis=1)))
def auc(a,b):
    return 100*(rankdata(np.r_[a,b])[:len(a)].sum()-len(a)*(len(a)+1)/2)/(len(a)*len(b))
def hscore(z,y,i,j,a,b):
    m=z[:,a]-z[:,b]
    s=m[y==i];t=m[y==j]
    return dict(H=s.mean()-t.mean(),auc=auc(s,t),true_auc=auc((z[:,i]-z[:,j])[y==i],(z[:,i]-z[:,j])[y==j]),
                pairOK=50*((s>0).mean()+(t<0).mean()),
                ij_top1=50*((z[y==i].argmax(1)==i).mean()+(z[y==j].argmax(1)==j).mean()),
                ab_top1=50*((z[y==a].argmax(1)==a).mean()+(z[y==b].argmax(1)==b).mean()),
                gap_i=s.mean(),gap_j=t.mean())
def paired(z,w,y):
    a=z.argmax(1);b=w.argmax(1)
    return dict(repaired=100*np.mean((a==y)&(b!=y)),broken=100*np.mean((b==y)&(a!=y)),
        changed=100*np.mean(a!=b),error_relabel=100*np.mean((a!=y)&(b!=y)&(a!=b)))
def probe(z,w,y,i,j,a,b):
    # Reference distribution made from all other choices of two wrong classes, given i,j.
    change=hscore(z,y,i,j,a,b)['H']-hscore(w,y,i,j,a,b)['H']
    contrasts=[]
    for c,d in combinations([k for k in range(z.shape[1]) if k not in (i,j)],2):
        if {c,d}=={a,b}:continue
        m=(z[:,c]-z[:,d])-(w[:,c]-w[:,d])
        contrasts.append(abs(m[y==i].mean()-m[y==j].mean()))
    return dict(abs_H=abs(change),others_abs=np.mean(contrasts),largest=float(abs(change)>max(contrasts))*100)
def difference(x,y):return {a:x[a]-y[a] for a in x}
def Hlog(q,y,i,j,a,b):
    # Algebra verification on equal per-class weighted validation windows
    k=q.shape[1];m=q[:,a]-q[:,b]
    return m[y==i].mean()-m[y==j].mean()
def levels():
    totals=[];diffs=[];checks=[]; null=[]
    for ds in FILES:
        labels=LABELS[ds].split();k=len(labels);B=.1*(1-1/k)
        for h in [1,2,3]:
            s=f'{ds}_{h}'
            if not (runs/(s+'.csv')).exists():continue
            meta=pd.read_csv(runs/(s+'.csv')).iloc[0].to_dict()
            design=np.load(runs/(s+'.npz'))
            if not meta['feasible']:checks.append(meta);continue
            i,j,a,b=[int(meta[n]) for n in 'ijab']
            for idx,n in zip([i,j,a,b],'ijab'):meta['name_'+n]=labels[idx]
            delta=.01251
            P,Q=design['Plus'],design['Minus']
            assert abs(np.sort(P)-np.sort(Q)).max()<1e-9 and abs(design['pi']@(P-Q)).max()<1e-9
            yall=design['y'];u=design['subject']
            pred={}
            for seed in seeds:
                paths={n:runs/(s+f'_{seed}_{n}.npz') for n in ['P3','P6','Plus','Minus','M3','M6']}
                if not all(v.exists() for v in paths.values()):continue
                zz={n:np.load(v)['logits'].astype(float) for n,v in paths.items()}
                assert all(np.isfinite(t).all() and t.shape==(len(yall),k) for t in zz.values())
                pred[seed]=zz
                for pid in np.unique(u):
                    sel=u==pid;y=yall[sel];Z={arm:v[sel] for arm,v in zz.items()}
                    info=dict(ds=ds,h=h,person=pid,seed=seed)
                    lev={}
                    for arm,z in Z.items():
                        scores=dict(**stat(z,y),**hscore(z,y,i,j,a,b))
                        lev[arm]=scores;totals.append(dict(**info,arm=arm,**scores))
                        weighted=np.sum((P-Q)[y]*z,axis=1)/np.bincount(y)[y]/k
                        assert abs(B*weighted.sum()-2*B*delta*scores['H'])<1e-11
                    for plus,minus in contrasts:
                        vals=difference(lev[plus],lev[minus])
                        shift=paired(Z[plus],Z[minus],y)
                        assert abs(vals['acc']-shift['repaired']+shift['broken'])<1e-8
                        focus=probe(Z[plus],Z[minus],y,i,j,a,b)
                        diffs.append(dict(**info,contrast=plus+'-'+minus,**vals,**shift,**focus))
            if len(pred)==2:
                for pid in np.unique(u):
                    sel=u==pid;y=yall[sel]
                    hh=lambda seed,arm:hscore(pred[seed][arm][sel],y,i,j,a,b)
                    diff1=difference(hh(seeds[0],'Plus'),hh(seeds[0],'Minus'))
                    diff2=difference(hh(seeds[1],'Plus'),hh(seeds[1],'Minus'))
                    row=dict(ds=ds,h=h,person=pid,H1=diff1['H'],H2=diff2['H'],auc1=diff1['auc'],auc2=diff2['auc'])
                    for arm in ['P6','P3','M6','M3']:
                        dc=difference(hh(seeds[0],arm),hh(seeds[1],arm))
                        row[arm+'_H']=dc['H'];row[arm+'_auc']=dc['auc']
                    null.append(row)
            checks.append(meta)
    pd.DataFrame(checks).to_csv(OUT/'designs.csv',index=False)
    pd.DataFrame(totals).to_csv(OUT/'person_level.csv',index=False)
    pd.DataFrame(null).to_csv(OUT/'seed_control.csv',index=False)
    df=pd.DataFrame(diffs);df.to_csv(OUT/'person_difference.csv',index=False)
    return df
def report(df):
    rng=np.random.default_rng(482013)
    stats=[];profile=[]; fold=[]
    metrics=list(df.columns[5:])
    for c,g in df.groupby('contrast'):
        per=g.groupby(['ds','person'])[metrics].mean()
        folded=g.groupby(['ds','h','seed'])[metrics].mean().reset_index()
        fold.append(folded.assign(contrast=c))
        groups={ds:t for ds,t in per.groupby(level=0)}
        boot={ds:t.values[rng.integers(len(t),size=(10000,len(t)))].mean(1) for ds,t in groups.items()}
        for name,sets in [(ds,[ds]) for ds in groups]+([('main',main)] if set(main)<=set(groups) else []):
            pts=pd.concat([groups[ds] for ds in sets])
            z=np.mean([boot[ds] for ds in sets],axis=0)
            means=pts.groupby(level=0).mean().mean()
            byseed=g[g.ds.isin(sets)].groupby(['ds','seed'])[metrics].mean().groupby(level=1).mean()
            for j,m in enumerate(metrics):
                stats.append(dict(ds=name,contrast=c,metric=m,mean=means[m],lo=np.quantile(z[:,j],.025),hi=np.quantile(z[:,j],.975),
                    people=len(pts),positive=(pts[m]>1e-9).sum(),negative=(pts[m]<-1e-9).sum(),
                    seed1=byseed.loc[seeds[0],m],seed2=byseed.loc[seeds[1],m] if seeds[1] in byseed.index else np.nan))
    pd.concat(fold).to_csv(OUT/'fold_seed.csv',index=False)
    s=pd.DataFrame(stats);s.to_csv(OUT/'differences.csv',index=False)
    print(s[s.metric.isin(['H','auc','true_auc','F1','repaired','broken','ij_top1','pairOK','acc','largest'])].pivot(index=['contrast','ds'],columns='metric',values='mean').round(3).to_string())
    a=pd.read_csv(OUT/'person_level.csv')
    z=a.groupby(['arm','ds'])[metrics[:4]].mean()
    q=z.reset_index();pd.concat([q,q[q.ds.isin(main)].groupby('arm',as_index=False)[metrics[:4]].mean().assign(ds='main')]).to_csv(OUT/'levels.csv',index=False)
if __name__=='__main__':report(levels())
