"""Can source be predicted within an activity from normalized acceleration on unseen people?"""
from pathlib import Path
from itertools import combinations
import sys
OUT=Path(__file__).resolve().parent
M=OUT.parent
sys.path.insert(0,str(M))
from signals import inputs,ce,pd,np,LABELS
from mix_score import ACTIONS
from sklearn.ensemble import ExtraTreesClassifier

t,raw,_,_=inputs(M/"_local_windows.npz" if (M/"_local_windows.npz").exists() else None)
# A separate diagnostic forest, never used to train or select any student.
x=ce.train.teacher_features(raw)[:,:32]
assert x.shape==(41423,32) and np.isfinite(x).all()
source=t.ds.map(dict(zip(LABELS,range(4)))).values
rows=[]
for a,b in combinations(range(4),2):
    inside=t.h.isin([a,b])
    for y,name in enumerate(ACTIONS):
        train=t.index[inside & (t.action==y)]
        test=t.index[~inside & (t.action==y)]
        u,v=t.loc[train],t.loc[test]
        assert set(zip(u.ds,u.person)).isdisjoint(set(zip(v.ds,v.person)))
        persons=u.groupby("ds").person.transform("nunique")
        visits=u.groupby(["ds","person"]).person.transform("size")
        w=len(u)/(4*persons*visits)
        np.testing.assert_allclose(w.groupby(u.ds).sum(),len(u)/4)
        clf=ExtraTreesClassifier(n_estimators=64,min_samples_leaf=5,max_features=8,random_state=1225,n_jobs=4)
        clf.fit(x[train],source[train],sample_weight=w)
        votes=clf.predict(x[test])
        for (d,p,h),ix in v.groupby(["ds","person","h"]).indices.items():
            rows.append([a,b,h,6-a-b-h,name,d,p,len(ix),100*(votes[ix]==source[test[ix]]).mean(),
                         *np.bincount(votes[ix],minlength=4)])
out=pd.DataFrame(rows,columns=["fit_a","fit_b","scored","outer","action","ds","person","n","correct_pct",*LABELS])
assert len(out)==112*5*3 and (out[list(LABELS)].sum(1)==out.n).all()
out.to_csv(OUT/"source_probe_people.csv",index=False)
score=out.groupby(["action","ds"]).correct_pct.mean().unstack().loc[ACTIONS,list(LABELS)]
score["macro"]=score.mean(axis=1)
score.to_csv(OUT/"source_probe.csv")
print(score.round(2),score.macro.mean())
print(out.groupby(["outer","action","ds"]).correct_pct.mean().groupby(level=0).mean())
