"""Score every seed separately on the same test cases. Resample people, never windows."""
from pathlib import Path
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from models import FINAL, scores

DRAWS=2000
METRICS=('macro_f1','accuracy')


def counts(d,p,k):
    y=np.repeat(d.class_id.to_numpy(np.int32),p.shape[-1])
    pred=p.reshape(len(p),-1).astype(np.int32)
    people,idx=np.unique(d.person.to_numpy(),return_inverse=True)
    person=np.repeat(idx,p.shape[-1])
    assert pred.shape==(len(p),len(y)) and pred.min()>=0 and pred.max()<k
    s=len(p)
    n=len(people)
    size=n*s*k
    slot=k*(s*person+np.arange(s)[:,None])
    true=np.bincount(k*person+y,minlength=n*k).reshape(n,1,k)
    den=np.bincount((slot+pred).ravel(),minlength=size).reshape(n,s,k)+true
    tp=np.bincount((slot+pred)[pred==y],minlength=size).reshape(n,s,k)
    return true[:,0],tp,den


def estimate(tp,den):
    # Input dimensions can include bootstrap draw, seed, and class.
    f1=(200*tp/np.maximum(den,1)).mean(axis=-1)
    acc=200*tp.sum(-1)/den.sum(-1)
    return np.stack([f1,acc],axis=-1)


def draw_weights(d,stratified=True):
    people=np.sort(d.person.unique())
    f=d.groupby('person').fold.first().loc[people].to_numpy()
    assert d.groupby('person').fold.nunique().max()==1
    if not stratified: f[:]=0
    w=np.zeros((DRAWS,len(people)))
    rnd=np.random.default_rng(14419)
    for lv in np.unique(f):
        pos=np.flatnonzero(f==lv)
        w[:,pos]=rnd.multinomial(len(pos),np.ones(len(pos))/len(pos),size=DRAWS)
    assert (w.sum(1)==len(people)).all()
    return w


def draws(tp,den,w):
    n,s,k=tp.shape
    t=(w@tp.reshape(n,-1)).reshape(-1,s,k)
    b=(w@den.reshape(n,-1)).reshape(-1,s,k)
    return estimate(t,b).mean(axis=1)


def analyze(out,prefix,d,k,methods,pairs,primary=(),stratified=True,include_rows=True,seed_ids=FINAL):
    # All values are unrounded until the final CSV write.
    assert set(primary)<=set(pairs)
    d=d.reset_index(drop=True)
    people=np.sort(d.person.unique())
    w=draw_weights(d,stratified)
    slots=next(iter(methods.values())).shape[-1]
    whole=[]; by_person=[]; by_class=[]; by_fold=[]; by_seed=[]
    sims={}; leave={}; seed_scores={}; person_acc={}; class_f1={}
    with threadpool_limits(limits=1):
        for name,p in methods.items():
            y=np.repeat(d.class_id.to_numpy(),slots)
            assert p.shape==(len(seed_ids),len(d),slots)
            support,tp,den=counts(d,p,k)
            t=tp.sum(0); b=den.sum(0)
            s=estimate(t,b)
            np.testing.assert_allclose(s,scores(y,p.reshape(len(p),-1),k),atol=1e-10)
            seed_scores[name]=s
            sims[name]=draws(tp,den,w)
            leave[name]=estimate(t-tp,b-den).mean(1)
            ap=estimate(tp,den)[:,:,1].mean(1)
            person_acc[name]=ap
            perclass=(200*t/np.maximum(1,b)).mean(0)
            class_f1[name]=perclass
            pos=support.sum(0)>0
            whole.append([name,len(d),len(people),pos.sum(),*s.mean(0),perclass[pos].mean(),ap.mean(),
                          *s.std(0,ddof=1),*s[:len(s)//2].mean(0),*s[len(s)//2:].mean(0)])
            if include_rows:
                for i,person in enumerate(people):
                    by_person.append([name,person,int(support[i].sum()//slots),int((support[i]>0).sum()),ap[i]])
                for c in range(k):
                    total=int(support[:,c].sum())
                    label=d[d.class_id==c].label.iat[0] if total else ''
                    by_class.append([name,c,label,int((support[:,c]>0).sum()),total//slots,perclass[c],
                                     t[:,c].mean(),(b[:,c]-total).mean()])
                for fold,g in d.groupby('fold'):
                    f=scores(np.repeat(g.class_id.to_numpy(),slots),p[:,g.index].reshape(len(p),-1),k).mean(0)
                    by_fold.append([name,fold,g.person.nunique(),len(g),g.class_id.nunique(),*f])
                for i,sd in enumerate(seed_ids):
                    by_seed.append([name,int(sd),*s[i]])
    center={}; delta={}
    for label,(a,b) in pairs.items():
        center[label]=(seed_scores[a]-seed_scores[b]).mean(0)
        delta[label]=sims[a]-sims[b]
    if primary:
        m=np.stack([np.abs(delta[label]-center[label]) for label in primary],axis=1)
        critical=np.quantile(m.max(axis=(1,2)),.95)
    contrasts=[]; audit=[]; cdelta=[]; sensitivity=[]
    for label,(a,b) in pairs.items():
        point=center[label]
        low,high=np.quantile(delta[label],[.025,.975],axis=0)
        byseed=seed_scores[a]-seed_scores[b]
        deleted=leave[a]-leave[b]
        dp=person_acc[a]-person_acc[b]
        for j,metric in enumerate(METRICS):
            q=critical if label in primary else np.nan
            contrasts.append([label,a,b,metric,point[j],low[j],high[j],point[j]-q,point[j]+q,
                              (byseed[:,j]>1e-10).sum(),(byseed[:,j]<-1e-10).sum(),
                              byseed[:,j].min(),byseed[:,j].max(),deleted[:,j].min(),deleted[:,j].max()])
        audit.append([label,len(people),dp.mean(),np.median(dp),int((dp>1e-10).sum()),
                      int((dp<-1e-10).sum()),int((np.abs(dp)<=1e-10).sum())])
        if include_rows:
            for i,person in enumerate(people):
                sensitivity.append([label,person,dp[i],*deleted[i]])
            for c,(part,lhs,rhs) in enumerate(zip((class_f1[a]-class_f1[b])/k,class_f1[a],class_f1[b])):
                cdelta.append([label,c,part,lhs,rhs])
            np.testing.assert_allclose((class_f1[a]-class_f1[b]).mean(),point[0],atol=1e-10)
    def save(name,rows,cols):
        z=pd.DataFrame(rows,columns=cols.split())
        z.to_csv(Path(out)/(prefix+'_'+name+'.csv'),index=False,float_format='%.10g')
        return z
    summary=save('scores',whole,'model records people supported macro_f1 accuracy supported_f1 equal_people_accuracy sd_f1 sd_acc early_f1 early_acc late_f1 late_acc')
    report=save('effects',contrasts,'comparison lhs rhs metric change lo hi family_lo family_hi seed_positive seed_negative seed_min seed_max omit_min omit_max')
    save('directions',audit,'comparison people mean_acc median_acc improved declined tied')
    if include_rows:
        save('people',by_person,'model person records classes accuracy')
        save('classes',by_class,'model class_id label people records f1 mean_tp mean_predicted')
        save('folds',by_fold,'model fold people records classes macro_f1 accuracy')
        save('seeds',by_seed,'model seed macro_f1 accuracy')
        save('leave_one',sensitivity,'comparison omit_person individual_acc_delta other_f1_delta other_accuracy_delta')
        save('components',cdelta,'comparison class_id contribution lhs_f1 rhs_f1')
    return summary,report
