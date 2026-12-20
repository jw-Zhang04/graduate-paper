"""Teacher target fidelity on training persons and acceleration-only held-out student evaluation."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import f1_score
from scipy.special import xlogy
P=Path(__file__).parent
def metrics(y,p):
    p=p.astype('float64')
    p/=p.sum(1,keepdims=True)
    a=p.argmax(1)
    t=p[np.arange(len(y)),y]
    cm=np.bincount(12*y+a,minlength=144).reshape(12,12)
    f=2*cm.diagonal()/np.maximum(cm.sum(0)+cm.sum(1),1)
    return [f.mean()*100,100*f[cm.sum(1)>0].mean(),100*np.mean(y==a),-np.log(np.maximum(t,1e-12)).mean(),t.mean(),-xlogy(p,p).sum(1).mean()]
metric_names=['f1','observed_f1','accuracy','nll','p_true','entropy']
def teachers():
    a=np.load(P/'teach.npz')
    u,y,names,pr=[a[k] for k in ['u','y','names','p']]
    results=[]
    for h in range(14):
        sel=u!=h
        truth=y[sel].repeat(2)
        for j,pre in enumerate(['rms','center']):
            for k,n in enumerate(names):
                p=pr[h,j,k,sel].reshape(-1,12)
                results.append([h+1,pre,n,len(truth),*metrics(truth,p)])
    df=pd.DataFrame(results,columns=['excluded','teacher','target','n']+metric_names)
    df.to_csv(P/'targets_folds.csv',index=False)
    df.groupby(['teacher','target'])[metric_names].mean().to_csv(P/'targets.csv')
    return df
def students():
    a=np.load(P/'predictions.npz')
    u,y,keys,pr=[a[k] for k in ['u','y','names','p']]
    assert len(y)==990 and len(keys)==len(set(keys))
    assert np.allclose(pr.sum(-1),1)
    ar=[]
    pred={}
    for k,q in zip(keys,pr):
        row=k.split('|')
        pred[tuple(row)]=q
        for h in range(15):
            s=(u==h) if h<14 else np.ones_like(y,dtype=bool)
            vals=metrics(y[s],q[s])
            if h==14: assert abs(vals[0]-100*f1_score(y[s],q[s].argmax(-1),average='macro'))<1e-10
            ar.append(row+[h+1 if h<14 else 0,len(y[s]),*vals])
    idx=['student','pre','teacher','target','route']
    df=pd.DataFrame(ar,columns=idx+['person','n']+metric_names)
    df.to_csv(P/'student_folds.csv',index=False)
    d=df.copy()
    d['route']=d.route.replace({'donor1':'exchange','donor2':'exchange'})
    d=d.groupby(idx+['person'])[metric_names].mean()
    per=d.reset_index().query('person>0').groupby(idx)[metric_names].mean()
    out=per.join(d.xs(0,level='person').add_prefix('pool_'))
    out.to_csv(P/'students.csv')
    rng=np.random.default_rng(60577)
    counts=rng.multinomial(14,np.ones(14)/14,20000)/14
    comparisons=[]
    def add(a,b,tag):
        dt=d.loc[a]-d.loc[b]
        x=dt.loc[1:14,'f1'].to_numpy()
        lo,hi=np.quantile(counts@x,[.025,.975])
        cor=loss=side=both=float('nan')
        if a in pred and b in pred:
            g=pred[a].argmax(1);f=pred[b].argmax(1)
            cor=((g==y)&(f!=y)).sum();loss=((g!=y)&(f==y)).sum()
            side=((g!=y)&(f!=y)&(f!=g)).sum()
            both=(f!=g).sum()
            assert (cor+loss+side)==both
        comparisons.append([*a,tag,'|'.join(b),x.mean(),lo,hi,(x>1e-10).sum(),(abs(x)<=1e-10).sum(),(x< -1e-10).sum(),dt.loc[0,'f1'],dt.loc[1:14,'observed_f1'].mean(),dt.loc[1:14,'nll'].mean(),both,cor,loss,side])
    for key in per.index:
        model,pre,tm,cond,route=key
        if tm=='none': continue
        if cond.endswith('_own'):
            add(key,(model,pre,tm,cond.replace('_own','_other'),route),'own-other')
        if route!='exact':continue
        for c in ['hard','ls']:add(key,(model,pre,'none',c,'direct'),'vs_'+c)
        if cond!='acc':add(key,(model,pre,tm,'acc','exact'),'vs_acc')
        for c in ['exchange','person_mean','class_mean']:add(key,(*key[:4],c),'vs_'+c)
    cols=idx+['contrast','reference','difference','low','high','pos','tie','neg','pooled_diff','observed_diff','nll_diff','changed','corrected','lost','both_wrong_changed']
    dif=pd.DataFrame(comparisons,columns=cols)
    dif.to_csv(P/'contrasts.csv',index=False)
    return out,dif
if __name__=='__main__':
    teachers()
    o,ct=students()
    print(pd.read_csv(P/'targets.csv').round(4).to_string(index=False))
    print(ct.query("pre=='center' and teacher=='center' and target=='wide_own' and route=='exact'").drop(columns=['reference']).round(4).to_string(index=False))

