"""Audit saved vote counts and pair differences across metrics and evaluation units."""
from pathlib import Path
import sys
from sklearn.metrics import f1_score
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

S=Path(__file__).resolve().parent
P=S.parent
sys.path.insert(0,str(P))
from paired import counts,draws,draw_weights,estimate
from models import FINAL

COMPARISONS={'spread_single':('spread','single'),'spread_random':('spread','random'),
             'two_single':('two','single'),'spread_two':('spread','two'),
             'all_spread':('all','spread'),'random_single':('random','single')}
PRIMARY=['spread_single','spread_random']
METHODS=['single','two','spread','random','all']
score_rows=[]; effects=[]; checks=[]; body=[]; directions=[]; seeds=[]; users=[]


def datasets(name):
    if name=='extra':
        dev=pd.read_csv(P.parent/'partial_choice_20261212'/'records.csv').query("part=='dev'")
        groups={'first':pd.read_csv(P/'fresh.csv'),'second':pd.read_csv(P/'followup'/'test.csv')}
        return dev,groups,15
    if name=='usc':
        d=pd.read_csv(P/'usc'/'files.csv').query('include==1')
    else:
        d=pd.read_csv(S/'events.csv')
    return d.query("part=='dev'"),{name:d.query("part=='test'")},12 if name=='usc' else 27


def inputs(name):
    dev,groups,k=datasets(name)
    t=pd.concat(groups.values(),ignore_index=True)
    with np.load(S/(name+'_pred.npz')) as z:
        for key,ref in [('seeds',FINAL),('train_record',dev.record),('record',t.record),('person',t.person),
                        ('fold',t.fold),('methods',METHODS)]:
            np.testing.assert_array_equal(z[key],ref)
        for f in np.unique(t.fold):
            assert not set(dev[dev.fold!=f].person)&set(t[t.fold==f].person)
        v=z['votes']
        assert v.shape==(len(METHODS),len(FINAL),len(t),3,k) and (v.sum(-1)==128).all()
        for method in METHODS:
            idx=z[method]
            if method=='all':
                assert (idx==np.arange(3*len(dev))).all()
                continue
            np.testing.assert_array_equal(idx%3,z['single']%3)
            for field in ('person','class_id','fold'):
                raw=dev[field].to_numpy()
                np.testing.assert_array_equal(raw[idx//3],raw[z['single']//3])
            assert (np.bincount(idx.ravel())==10).all()
            sets=idx.reshape(-1,3)//3
            num=np.array([len(set(x)) for x in sets])
            checks.append([name,method,len(num),*np.bincount(num,minlength=4)[1:],num.mean()])
    n=0
    for tag,d in groups.items():
        yield tag,d.reset_index(drop=True),v[:,:,n:n+len(d)],k
        n+=len(d)


def score(name,d,v,k):
    w=draw_weights(d,name in ('first','second'))
    people=np.unique(d.person)
    delta={}
    for mode,table in [('window',v),('record',v.sum(axis=3,keepdims=True))]:
        obs={}; sim={}; individual={}
        for method,z in zip(METHODS,table):
            ties=(z==z.max(-1,keepdims=True)).sum(-1)>1
            p=z.argmax(-1)
            _,tp,den=counts(d,p,k)
            pts=estimate(tp.sum(0),den.sum(0))
            obs[method]=pts
            sim[method]=draws(tp,den,w)
            ap=estimate(tp,den)[:,:,1].mean(1)
            individual[method]=ap
            y=np.repeat(d.class_id.to_numpy(),p.shape[2])
            check=[[100*f1_score(y,r,labels=np.arange(k),average='macro',zero_division=0),100*(y==r).mean()]
                   for r in p.reshape(len(p),-1)]
            np.testing.assert_allclose(pts,check,atol=1e-10)
            score_rows.append([name,mode,method,len(people),len(d),k,*pts.mean(0),ap.mean(),*pts.std(0,ddof=1),ties.mean()*100])
            for j,sd in enumerate(FINAL):
                seeds.append([name,mode,method,sd,*pts[j]])
            if 'placement' in d:
                for side,g in d.groupby('placement'):
                    hit=(p[:,g.index]==g.class_id.to_numpy()[None,:,None])
                    body.append([name,mode,method,side,len(g),g.class_id.nunique(),100*hit.mean()])
        for key,(lhs,rhs) in COMPARISONS.items():
            diff=obs[lhs]-obs[rhs]
            dist=sim[lhs]-sim[rhs]
            dp=individual[lhs]-individual[rhs]
            directions.append([name,mode,key,len(dp),int((dp>1e-10).sum()),int((dp< -1e-10).sum()),
                               int((abs(dp)<=1e-10).sum()),dp.mean(),np.median(dp)])
            if key in PRIMARY:
                users.extend([[name,mode,key,u,q] for u,q in zip(people,dp)])
            delta[mode,key]=(diff,dist)
    errors=np.stack([np.abs(sim-obs.mean(0)) for (_,key),(obs,sim) in delta.items() if key in PRIMARY],1)
    assert errors.shape==(len(w),4,2)
    q=np.quantile(errors.max((1,2)),.95)
    for (mode,key),(obs,sim) in delta.items():
        lo,hi=np.quantile(sim,[.025,.975],axis=0)
        for j,m in enumerate(['macro_f1','accuracy']):
            point=obs[:,j].mean()
            margin=q if key in PRIMARY else np.nan
            effects.append([name,mode,key,m,point,lo[j],hi[j],point-margin,point+margin,
                            int((obs[:,j]>1e-10).sum()),int((obs[:,j]<-1e-10).sum())])


def main():
    for name in ('extra','usc','utd','center'):
        for args in inputs(name): score(*args)
    for file,rows,cols in [
        ('scores',score_rows,'sample unit method people recordings classes macro_f1 accuracy equal_people_accuracy sd_f1 sd_acc ties_pct'),
        ('seeds',seeds,'sample unit method seed macro_f1 accuracy'),
        ('coverage',checks,'sample method groups one two three mean_sources'),
        ('placement',body,'sample unit method placement records classes accuracy'),
        ('directions',directions,'sample unit comparison people improved declined tied mean_change median_change'),
        ('people',users,'sample unit comparison person accuracy_change'),
        ('effects',effects,'sample unit comparison metric change lo hi family_lo family_hi positive negative')]:
        data=pd.DataFrame(rows,columns=cols.split())
        data.to_csv(S/(file+'.csv'),index=False,float_format='%.10g')
        if file=='effects':
            print(data[data.comparison.isin(PRIMARY)].pivot(
                index=['sample','unit'],columns=['comparison','metric'],values='change').round(3).to_string())


if __name__=='__main__':
    with threadpool_limits(limits=1): main()
