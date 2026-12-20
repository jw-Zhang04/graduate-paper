"""UTD only. Hold out the last recorded trial per person/action, with the four existing folds."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

from baseline import ROOT, fit, data, init_workers, worker_args, train, SEEDS
from split_check import OUT, ORIGINAL
import replicate as kd

ARCH = ("CNN", "GRU")
OLD = ROOT / "phase9/results/UTD"


def cell(job):
    h, seed = job
    x, labels, person, fold, targets, test = train.tensors
    use = fold != h
    # Replay the common initialization rule from split_check for hard-label classification.
    train.tensors = x, labels, person, use.astype(int), None, test
    _, ce = fit(("UTD", (0,), seed, "motion", 95, {65:None, 95:None}))
    train.tensors = x, labels, person, fold, targets, test
    y, u, g = labels.numpy()[use], person[use], fold[use]
    e = targets[h,]
    v = kd.permute(u, y, g, "UTD", h, seed)
    p, r = kd.project(e, y, u), kd.project(e, y, v)
    kd.audit(e, p, y, u)
    kd.audit(e, r, y, v)
    base = kd.make_targets(y, u, e, np.random.default_rng(0))[0]["H"]
    cp, cr = kd.kl(p,e), kd.kl(r,e)
    if cp >= cr:
        r, _ = kd.match(r, base, e, cp)
    else:
        p, _ = kd.match(p, base, e, cr)
    assert abs(kd.kl(p,e)-kd.kl(r,e)) < 1e-10
    targets[(h,), "Pm"], targets[(h,), "Rm"] = p, r
    diff = []
    for arch in ARCH:
        _, z, _ = train.run(((h,), seed, 30), ("Pm","Rm"),
                            student=kd.recurrent if arch=="GRU" else None, grid=(30,))
        diff.append(z[0][0].astype(float)-z[1][0])
    return ce, np.stack(diff)


def response(d, test, hints, z):
    # Within each person, an action gets one vote independent of its number of trials.
    rows = []
    for h in range(4):
        tr = d[~d["eval"] & (d.fold!=h)]
        e = hints[h,]
        ref = kd.shared(e, tr.assign(person=tr.fold))[0]
        direction = pd.DataFrame(e-ref).groupby([tr.person.to_numpy(), tr.y.to_numpy()]).mean()
        for u, rec in test[test.fold!=h].groupby("person"):
            new = rec.fold.iat[0]
            values = []
            for c, group in rec.groupby("y"):
                delta = np.take(z[[h,new]],group.index,axis=-2).mean(axis=-2)
                values.append(delta @ direction.loc[(u,c)].to_numpy())
            a = np.mean(values,axis=0)
            for j, arch in enumerate(ARCH):
                for i, seed in enumerate(SEEDS):
                    rows.append((arch, u, seed, *a[:,i,j]))
    return pd.DataFrame(rows,columns=["arch","person","seed","seen","unseen"]).groupby(
        ["arch","person","seed"]).mean()


def main():
    old, raw = data("UTD")
    last = old.trial.eq(old.groupby(["person","y"]).trial.transform("max"))
    d = old.assign(**{"eval":last})
    test = old[old["eval"]].reset_index(drop=True)
    single = last[old["eval"]].to_numpy()
    assert not d[last].duplicated(["person","y"]).any() and last.sum()==216
    assert d[~last].groupby(["person","y"]).size().min()==2
    hints, _, _ = kd.teachers(d,kd.teacher_features(raw))
    args = worker_args(d,raw,hints)
    # Only excluded people are scored on both late trials. For seen people use only the last.
    args = (*args[:-1], worker_args(old,raw,None)[-1])
    jobs = [(h,s) for h in range(4) for s in SEEDS]
    scores, changes = [], []
    with ProcessPoolExecutor(8,initializer=init_workers,initargs=args) as pool:
        for (h,s),(ce,diff) in zip(jobs,pool.map(cell,jobs),strict=True):
            changes.append(diff[:,single])
            fit_people = set(d[~last & (d.fold!=h)].person)
            for u,g in test[test.fold==h].groupby("person"):
                assert u in ORIGINAL[h] and u not in fit_people
                for epoch,z in ce.items():
                    scores.append((u,s,epoch,*train.by_person(z[g.index],g.y.to_numpy(),g.person.to_numpy())))
            if s==SEEDS[-1]:
                print("finished fold",h,flush=True)
    ce = pd.DataFrame(scores,columns="person seed epoch f1 nll".split())
    assert len(ce)==96 and not ce.duplicated(["person","seed","epoch"]).any()
    ce.to_csv(OUT/"one_trial_ce.csv",index=False)
    print(ce.groupby("epoch")[["f1","nll"]].mean())
    z = np.stack(changes).reshape(4,6,2,216,27)
    new = response(d,test[single].reset_index(drop=True),hints,z)
    previous = []
    for arch in ARCH:
        with np.load(OLD/arch/"predictions.npz") as buf:
            col = buf["arms"].tolist()
            a = buf["logits"][:,:,:,buf["endpoints"].tolist().index("30")]
            previous.append(a[:,:,col.index("Pm")].astype(float)-a[:,:,col.index("Rm")])
    z0 = np.stack(previous,axis=2)
    with np.load(OLD/"targets.npz") as archive:
        prior = { (h,):archive[f"e_{h}"] for h in range(4) }
    both = response(old,test,prior,z0)
    for arch in ARCH:
        prior_rows = pd.read_csv(OLD/arch/"profiles.csv.gz")
        t = prior_rows[prior_rows.endpoint.astype(str)=="30"]
        check = (t.Pm-t.Rm).groupby([t.person,t.seed,t.role]).mean().unstack()
        np.testing.assert_allclose(both.loc[arch].values,check.values,rtol=0,atol=1e-12)
    common = response(old,test[single].reset_index(drop=True),prior,z0[:,:,:,single,:])
    result = pd.concat({"two":both,"two_score_last":common,"one":new},names=["reserved"])
    result["gap"] = result.seen-result.unseen
    result.to_csv(OUT/"one_trial_response.csv")
    people = result.groupby(["reserved","arch","person"]).mean()
    print(people.groupby(["reserved","arch"]).mean()*1000)
    print(people.lt(0).groupby(["reserved","arch"]).sum())


if __name__=="__main__":
    main()
