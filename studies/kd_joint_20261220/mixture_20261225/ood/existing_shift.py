"""Separate the original split, the evaluation index, and the choice of metric."""
from pathlib import Path
import sys
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from check_plan import read,LABELS,np,pd


def raw(t):
    return pd.crosstab(t.ds,t.action).loc[list(LABELS),range(5)].to_numpy()/len(t)


def person(t):
    counts=pd.crosstab([t.ds,t.person],t.action)
    return counts.div(counts.sum(1),axis=0).groupby(level=0).mean().loc[list(LABELS)].to_numpy()/4


def tv(a,b):
    return 50*np.abs(a-b).sum()


train,ev=read("train"),read("evaluation")
dist=pd.read_csv(OUT/"cell_distribution.csv")
rows=[]
for h in range(4):
    test=ev[ev.h==h]
    candidate=train[train.h==h]
    assert set(zip(test.ds,test.person))==set(zip(candidate.ds,candidate.person))
    a,b,c=raw(train[train.h!=h]),raw(candidate),raw(test)
    d=person(test)
    u=np.full_like(a,.05)
    def sampled(case):
        t=dist[(dist.h==h)&(dist.method=="sample")&(dist.case==case)]
        return t.exposure.values.reshape(4,5)
    for name,x,y in [("holdout_same_index",a,b),("switch_index_same_people",b,c),
                     ("train_to_test_raw",a,c),("equal_loss_to_test_raw",u,c),
                     ("equal_draw_to_test_raw",sampled("equal"),c),
                     ("walk80_draw_to_test_raw",sampled("walk80"),c),
                     ("equal_loss_to_person",u,d),("train_to_person",a,d),
                     ("equal_draw_to_person",sampled("equal"),d)]:
        np.testing.assert_allclose([x.sum(),y.sum()],1)
        rows.append(dict(h=h,contrast=name,joint=tv(x,y),action=tv(x.sum(0),y.sum(0)),
                         source=tv(x.sum(1),y.sum(1))))
result=pd.DataFrame(rows)
result.to_csv(OUT/"existing_shift.csv",index=False)
print(result.groupby("contrast")[["joint","action","source"]].mean().round(4))
print("Each source, mean over people, then equal source weight:")
print((400*person(ev)).round(3))
print("All sources:",(100*person(ev).sum(0)).round(3))
print("Largest within-source action gap in training (percentage points):")
p=raw(train)
print((100*np.ptp(p/p.sum(1,keepdims=True),axis=0)).round(2))
