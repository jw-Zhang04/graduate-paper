"""Post-hoc paired summaries. Subject resampling is conditional on the trained models."""
from pathlib import Path
import numpy as np,pandas as pd
from scores import metrics
P=Path(__file__).parent
W=np.random.default_rng(60577).multinomial(14,np.ones(14)/14,20000)/14
def report(x):
    v=np.asarray(x);assert v.shape==(14,)
    return [v.mean(),*np.quantile(W@v,[.025,.975]),(v>1e-9).sum(),(v< -1e-9).sum()]
def run():
    a=np.load(P/'natural_targets.npz');b=np.load(P/'natural_predictions.npz')
    y=a['y'].repeat(2);u=a['u'].repeat(2)
    pr=dict(zip(b['names'],b['p']));ids=np.arange(len(u))
    one=np.eye(12)[y];prows=[];srows=[];classes=[];batches=[]
    def score(x):
        x=x.astype('float64')
        x/=x.sum(1,keepdims=True)
        top=x.argmax(1)
        cm=np.bincount(144*u+12*y+top,minlength=2016).reshape(14,12,12)
        f=200*np.diagonal(cm,axis1=1,axis2=2)/np.maximum(1,cm.sum(1)+cm.sum(2))
        bs=((x-one)**2).sum(1)
        nll=-np.log(np.maximum(x[ids,y],1.e-12))
        return top,f,bs,nll
    def byperson(x):
        return np.array([x[u==i].mean() for i in range(14)])
    def compare(key,z,w):
        first,f,bs,n=score(z);second,g,bs0,n0=score(w)
        change=first!=second
        better=(first==y)&change
        worse=(second==y)&change
        F=(f-g).mean(1);nd=byperson(n-n0);bd=byperson(bs-bs0)
        same=byperson((n-n0)*(~change));diff=byperson((n-n0)*change)
        assert np.allclose(same+diff,nd)
        pooled=metrics(y,z)[0]-metrics(y,w)[0]
        srows.append(key+report(F)+report(nd)+report(bd)+[pooled,change.sum(),better.sum(),worse.sum(),same.mean(),diff.mean()])
        for k in range(12):
            classes.append(key+[k,f[:,k].mean(),g[:,k].mean(),(f-g)[:,k].mean()])
        for i in range(14):
            prows.append(key+[i+1,F[i],nd[i],bd[i],same[i],diff[i]])
        if key[0]!='teacher':batches.append([F,nd,bd])
    for g,source in enumerate(['acc','wide']):
        ts=[np.vstack([a['p'][j,i,g,a['u']==j].reshape(-1,12) for j in range(14)]) for i in range(2)]
        compare(['teacher','-',source,0],*ts)
        for arch in ['linear','rbf']:
            for sm in ['center','rms']:
                for temp in [1,2]:
                    vals=[pr['|'.join([arch,sm,source,pre,pre,str(temp)])] for pre in ['rms','center']]
                    compare([arch,sm,source,temp],*vals)
    idcols=['model','input','source','T']
    main=pd.DataFrame(srows,columns=idcols+[k+'_'+a for k in ['F1','NLL','Brier'] for a in ['d','lo','hi','pos','neg']]+['pooled_F1','changed','corrected','lost','same_nll','diff_nll'])
    main.to_csv(P/'natural_contrasts.csv',index=False)
    pd.DataFrame(prows,columns=idcols+['subject','F1','NLL','Brier','same_nll','diff_nll']).to_csv(P/'natural_people.csv',index=False)
    pd.DataFrame(classes,columns=idcols+['class_index','rms','center','difference']).to_csv(P/'natural_classes.csv',index=False)
    combined=np.mean(batches,axis=0)
    pd.DataFrame([report(x) for x in combined],columns=['mean','lo','hi','pos','neg'],index=['F1','NLL','Brier']).to_csv(P/'natural_descriptive_16.csv')
    print(main.query('model=="teacher" or (source=="wide" and input=="rms" and T==1)').round(4).to_string(index=False))
    print('all 16 summary', *[np.round(report(v),5) for v in combined])
    # In the three-recording design, estimate what changes in training targets when auxiliary exposure is varied.
    z=np.load(P/'teach.npz');rows=[]
    for h,p in enumerate(z['p']):
        i=z['u']!=h;labels=z['y'][i].repeat(2)
        for m,nm in enumerate(['rms','center']):
            for j,v in [(1,'natural'),(3,'wide'),(5,'shift')]:
                a=p[m,j,i].reshape(-1,12).astype('float64');b=p[m,j+1,i].reshape(-1,12).astype('float64')
                a/=a.sum(1,keepdims=True);b/=b.sum(1,keepdims=True)
                s=a.argmax(1)==labels;t=b.argmax(1)==labels
                la=a[np.arange(len(labels)),labels];lb=b[np.arange(len(labels)),labels]
                ch=a.argmax(1)!=b.argmax(1)
                gap=lambda pr:np.diff(np.sort(pr,axis=1)[:,-2:],1).ravel()
                rows.append([h+1,nm,v,s.size,(~s&t).sum(),(s&~t).sum(),ch.sum(),la.mean(),lb.mean(),np.median(gap(a)[~s&t]),np.median(gap(b)[~s&t]),np.abs(a-b).sum(1).mean()/4,((lb-la)>0).mean(),(lb-la).mean()/2])
    col='excluded teacher view N corrected lost flip p0 p1 median_gap0_corrected median_gap1_corrected mix_tv p_increase d_mixed_p'.split()
    tab=pd.DataFrame(rows,columns=col)
    tab.to_csv(P/'source_target_shift.csv',index=False)
    tab.drop(columns='excluded').groupby(['teacher','view']).mean().to_csv(P/'source_target_means.csv')
    q=pd.read_csv(P/'contrasts.csv').query("pre==teacher and route=='exact' and contrast=='vs_exchange'")
    q[['student','pre','target','difference','nll_diff']].to_csv(P/'exact_exchange_28.csv',index=False)
if __name__=='__main__':run()

