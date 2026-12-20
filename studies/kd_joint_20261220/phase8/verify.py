"""Independent optimizer on small examples and alternate scoring of all new outer fits."""
import sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import f1_score
from scipy.special import log_softmax
from mechanisms import metadata, OUT, SETS, read_pilot, target_path, make_targets, protect
from train import by_person


def reference(e,h,r):
    # Solve the primal directly. Test fixtures have true class 0 and one subject.
    block = e[:,1:].ravel()
    x = h[:,1:]
    n,k = x.shape
    m = np.vstack([np.repeat(np.eye(n),k,axis=1),np.tile(np.eye(k)[:-1],n)])
    cap = np.ones_like(x)
    cap[np.arange(n),r-1] = h[np.arange(n),r]
    opt = minimize(lambda b:b@np.log(b/block),x.ravel(),jac=lambda b:1+np.log(b/block),
                   bounds=list(zip(np.full(x.size,1e-12),cap.ravel())),method="SLSQP",
                   constraints=dict(type="eq",fun=lambda b:m@(b-x.ravel()),jac=lambda b:m),
                   options=dict(ftol=1e-12,maxiter=500))
    assert opt.success,opt.message
    return opt.x.reshape(x.shape)


def examples():
    e = np.array([[.6,.35,.05],[.6,.05,.35]])
    h = np.array([[.6,.2,.2]]*2)
    for r,answer in [([1,2],h),([2,1],e),([1,1],h)]:
        np.testing.assert_allclose(protect(e,h,[0,0],[1,1],r),answer,atol=1e-10)
    rng = np.random.default_rng(31)
    errs = []
    for n,k in [(4,4),(6,5),(9,7)]:
        teacher = rng.dirichlet(np.full(k,2.),size=n)
        y,u = np.zeros(n,dtype=int),np.ones(n,dtype=int)
        # Only one true class in this fixture. Compute H directly for that class.
        h = teacher.copy()
        cols = teacher[:,1:].sum(0)
        h[:,1:] = (1-h[:,[0]])*(cols/cols.sum())
        source = np.roll(np.arange(n),1)
        for r in (np.ones(n,dtype=int),1+np.arange(n)%(k-1)):
            for donor in (None,source):
                q = protect(teacher,h,y,u,r,donor)
                target = teacher if donor is None else teacher[donor]
                oracle = reference(target,h,r)
                errs.append(abs(q[:,1:]-oracle).max())
    assert max(errs)<2e-6
    print(len(errs),"primal solutions, largest probability difference",max(errs))


def replay():
    s = pd.read_csv(OUT/"scores.csv.gz",dtype={"endpoint":str})
    s = s[(s.endpoint=="30")&s.arm.isin(["Q","M"])]
    idx = ["dataset","teacher","person","seed","arm"]
    table = s.set_index(idx,verify_integrity=True)
    diffs,train_err = [],[]
    for ds in SETS:
        d = metadata(ds)
        train = d[~d["eval"]]
        test = d[d["eval"]].reset_index(drop=True) if d["eval"].any() else d
        r,_ = read_pilot(ds,d)
        for tag in ("tree","deep") if ds!="PAMAP2" else ("tree",):
            path = OUT/ds/tag
            log = pd.read_csv(path/"fit.csv.gz").query("epoch==30").set_index(["h","seed","arm"])
            checks = pd.read_csv(path/"constraints.csv",dtype={"held":str})
            assert len(checks[checks.arm=="Q"])==len(r) and checks.column_error.max()<1.1e-10
            with np.load(path/"predictions.npz") as a, np.load(target_path(ds,tag)) as t:
                for h,rows in test.groupby("fold"):
                    tr = train[train.fold!=h]
                    assert set(rows.person).isdisjoint(tr.person)
                    e = t[f"e_{h}"]
                    y,u = tr.y.to_numpy(),tr.person.to_numpy()
                    base = make_targets(y,u,e,np.random.default_rng(0))[0]["H"]
                    q = protect(e,base,y,u,r[h,])
                    groups = pd.DataFrame(q-base).groupby([y,u]).sum()
                    assert groups.abs().max().max()<1.1e-10
                    assert ((q-base)[np.arange(len(y)),r[h,]]<=0).all()
                    for seed in a["seeds"]:
                        for j,arm in enumerate(a["arms"]):
                            z = a[f"fit_{h}_{seed}"][j]
                            ref = log.loc[(h,seed,arm),["train_f1","train_nll"]].to_numpy()
                            train_err.append(abs(ref-by_person(z,y,u)).max())
                            pred = a[f"z_{h}_{seed}"][j].astype(float)
                            if len(pred)==len(test):
                                pred = pred[test.fold==h]
                            for person in rows.person.unique():
                                use = rows.person==person
                                y0,b = rows.y.to_numpy()[use],pred[use]
                                f1 = 100*f1_score(y0,b.argmax(1),average="macro",
                                                  labels=np.arange(b.shape[1]),zero_division=0)
                                nll = -log_softmax(b,axis=1)[np.arange(len(b)),y0].mean()
                                row = table.loc[ds,tag,person,seed,arm]
                                diffs.append([abs(f1-row.F1),abs(nll-row.NLL)])
    assert len(diffs)==len(s) and np.max(diffs)<1e-10 and max(train_err)<1e-5
    print(len(diffs),"held-out F1/NLL pairs, max errors",np.max(diffs,axis=0))
    print(len(train_err),"training checks, max error",max(train_err))


if __name__=="__main__":
    examples()
    if "--examples" not in sys.argv:
        replay()
