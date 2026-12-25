"""Count the training distribution from indices, loss coefficients and actual draw streams."""
from pathlib import Path
import sys
OUT = Path(__file__).resolve().parent
M = OUT.parent
sys.path.insert(0, str(M))
from check_plan import read, np, pd, LABELS
from engine import weights
from sample_fit import PLAN, CONDITIONS, SEEDS, draws
from mix_score import ACTIONS


def cells(t):
    return pd.crosstab(t.ds,t.action).loc[list(LABELS),range(5)].to_numpy()


def profile():
    t0, e0 = read("train"),read("evaluation")
    ds = list(LABELS)
    assert len(t0)==41423 and len(e0)==38267
    pool=cells(t0)
    budget=pd.read_csv(M/"budget.csv").set_index("h")
    streams,people,splits,sampled,teacher=[],[],[],[],[]
    for h in range(4):
        t=t0[t0.h!=h].reset_index(drop=True)
        e=e0[e0.h==h]
        epochs=int(budget.loc[h,"epochs"])
        assert epochs==6
        assert not set(zip(t.ds,t.person)) & set(zip(e.ds,e.person))
        assert len(t.drop_duplicates(["ds","person"]))+len(e.drop_duplicates(["ds","person"]))==112
        b=cells(t)
        z=cells(e)
        coef=weights(t)
        ids=5*t.ds.map(dict(zip(ds,range(4)))).values+t.action.values
        def group(v):
            return np.bincount(ids,weights=v,minlength=20).reshape(4,5)
        def add(name,case,count,loss):
            assert count.sum()==epochs*len(t)
            np.testing.assert_allclose(loss.sum(),1)
            for i,d in enumerate(ds):
                for j,a in enumerate(ACTIONS):
                    streams.append(dict(h=h,source=d,action=a,method=name,case=case,
                        eligible=pool[i,j],train=b[i,j],held_out=z[i,j],presentations=int(count[i,j]),
                        exposure=count[i,j]/count.sum(),loss=loss[i,j],train_within_source=b[i,j]/b[i].sum(),
                        train_pct_of_cell=b[i,j]/pool[i,j],held_out_share=z[i,j]/len(e)))
        for name,w in coef.items():
            add("weight",name,b*epochs,group(w))
        # Counts per cell are fixed by the largest-remainder allocation. Visits per window vary.
        for case in CONDITIONS:
            quota=None
            for s in SEEDS:
                seq,diag=draws(t,PLAN[case],h,s,epochs)
                with np.load(M/"sampling"/f"f{h}_{s}.npz") as orig:
                    for k,v in diag.items():
                        np.testing.assert_equal(orig["audit_"+k][CONDITIONS.index(case)],v)
                counts=np.bincount(seq,minlength=len(t))
                n=group(counts)
                if quota is None:
                    quota=n
                np.testing.assert_array_equal(n,quota)
                unique=group(counts>0)
                for i,d in enumerate(ds):
                    for j,a in enumerate(ACTIONS):
                        sampled.append(dict(h=h,seed=s,case=case,source=d,action=a,
                            train=b[i,j],unique=int(unique[i,j]),draws=int(n[i,j]),
                            max_visits=counts[ids==5*i+j].max()))
            add("sample",case,quota,quota/quota.sum())
        for i,d in enumerate(ds):
            x=t[t.ds==d]
            orig=t0[t0.ds==d].person.nunique()
            n=x.person.nunique()
            assert n+e[e.ds==d].person.nunique()==orig
            splits.append(dict(h=h,source=d,people=orig,train_people=n,test_people=orig-n,
                train_people_pct=100*n/orig,pool_windows=pool[i].sum(),train_windows=b[i].sum(),
                train_pct_of_pool=100*b[i].sum()/pool[i].sum(),pct_of_train=100*b[i].sum()/len(t),
                presented=epochs*b[i].sum(),test_windows=z[i].sum()))
            for v,sc in x.groupby("h"):
                fit=x[x.h!=v]
                teacher.append(dict(outer=h,source=d,scored_fold=v,teacher_people=fit.person.nunique(),
                      teacher_windows=len(fit),scored_people=sc.person.nunique(),scored_originals=len(sc)))
            for p,u in x.groupby("person"):
                people.append(dict(h=h,source=d,person=p,train=len(u),**dict(zip(ACTIONS,np.bincount(u.action,minlength=5))),
                           exposure=len(u)/len(t),loss=coef["equal"][u.index].sum()))
    split=pd.DataFrame(splits)
    assert (split.groupby("source").train_windows.sum()==3*split.groupby("source").pool_windows.first()).all()
    assert split.test_windows.sum()==len(e0)
    split.to_csv(OUT/"splits.csv",index=False)
    pd.DataFrame(teacher).to_csv(OUT/"teacher_folds.csv",index=False)
    pd.DataFrame(streams).to_csv(OUT/"cell_distribution.csv",index=False)
    pd.DataFrame(sampled).to_csv(OUT/"sample_coverage.csv",index=False)
    pd.DataFrame(people).to_csv(OUT/"train_people.csv",index=False)
    print(split.round(2).to_string(index=False))


if __name__=="__main__":
    profile()
