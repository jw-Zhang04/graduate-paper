"""Descriptive recording-vs-window differences paired by participant and randomisation."""
from capacity_fit import C,meta,K,np,pd,SPLITS,CHOICES,MODES,WIDTHS,threadpool_limits
from paired import estimate,draws,draw_weights
from sklearn.metrics import f1_score


def stats(d,y,p,w):
    people,g=np.unique(d.person,return_inverse=True)
    n=len(people)
    s=len(SPLITS)
    ind=(np.repeat(g,3)*s+np.arange(s)[:,None])*K
    def tally(a):
        return np.bincount(a.ravel(),minlength=n*s*K).reshape(n,s,K)
    tp=tally((ind+y)[p==y])
    den=tally(ind+y)+tally(ind+p)
    a=estimate(tp.sum(0),den.sum(0))
    independent=[[100*f1_score(t,r,labels=np.arange(K),average='macro',zero_division=0),
                  100*(t==r).mean()] for t,r in zip(y,p)]
    np.testing.assert_allclose(a,independent,atol=1e-10)
    return a,draws(tp,den,w)


def main():
    d=meta('dev')
    w=draw_weights(d,False)
    with np.load(C/'predictions.npz') as z:
        for key,value in [('record',d.record),('models',CHOICES),('modes',MODES),('widths',WIDTHS),('split',SPLITS)]:
            np.testing.assert_array_equal(z[key],value)
        tags=z['tags']
        assert (tags[:,0]==d.class_id.to_numpy()).all()
        for rows in d.groupby('person').indices.values():
            np.testing.assert_array_equal(np.sort(tags[:,0,rows],axis=1),np.sort(tags[:,1,rows],axis=1))
        folds=z['folds']
        train=z['train_f1']
        pred=z['pred']
    crossed=np.ptp(folds.reshape(len(SPLITS),2,len(d),3),axis=-1)>0
    assert not crossed[:,1].any()
    check=pd.DataFrame(dict(split=SPLITS,permutation_changes=(tags[:,0]!=tags[:,1]).sum(1),
                            crossing_row=crossed[:,0].sum(1),crossing_record=crossed[:,1].sum(1)))
    check.to_csv(C/'support.csv',index=False)
    print('Participants',d.person.nunique(),'mean counts per 582',check.iloc[:,1:].mean().to_dict())
    rows=[]; results=[]; effects=[]
    for h,q,b in np.ndindex(2,2,len(CHOICES)):
        y=np.repeat(tags[:,q],3,axis=1)
        key=[WIDTHS[h],['actual','permuted'][q],CHOICES[b]]
        paired=[]
        for m in (0,1):
            val,sim=stats(d,y,pred[:,m,h,q,b],w)
            tr=train[:,m,h,q,b].mean(1)
            paired.append((val,sim))
            for i,s in enumerate(SPLITS):
                rows.append([*key,MODES[m],s,s+1000,tr[i],*val[i]])
            results.append([*key,MODES[m],tr.mean(),*val.mean(0),*val.std(axis=0,ddof=1)])
        delta,dist=[a-bb for a,bb in zip(*paired)]
        lo,hi=np.quantile(dist,[.025,.975],axis=0)
        for j,metric in enumerate(['macro_f1','accuracy']):
            effects.append([*key,metric,delta[:,j].mean(),lo[j],hi[j],int((delta[:,j]>1e-10).sum()),
                            int((delta[:,j]<-1e-10).sum()),delta[:,j].min(),delta[:,j].max()])
    for name,a,fields in [('scores',results,'mode train_f1 macro_f1 accuracy sd_f1 sd_acc'),
                          ('seeds',rows,'mode split model_seed train_f1 macro_f1 accuracy'),
                          ('effects',effects,'metric row_minus_record lo hi positive negative minimum maximum')]:
        df=pd.DataFrame(a,columns=('frames labels method '+fields).split())
        df.to_csv(C/(name+'.csv'),index=False,float_format='%.10g')
        if name=='effects':
            print(df.query("metric=='macro_f1'").round(3).to_string(index=False))


if __name__=='__main__':
    with threadpool_limits(limits=1): main()
