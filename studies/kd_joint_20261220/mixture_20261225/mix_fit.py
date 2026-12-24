"""Shared five-class student, cross-fitted teachers and three fixed training distributions."""
from time import perf_counter
from signals import inputs, ce, torch, base, np, pd, sys, Path, HERE, teacher_parts, projected
from engine import weights, present, fit, PLAN
from pilot import choose

SEEDS = [9101,9102,9103,9201,9202,9203]
ARMS = ["CE","LS10","P3","P6","Fold"]


def teachers(t,features,only_six=False):
    models = {}
    for (ds,v),take in t.groupby(["ds","h"]).indices.items():
        keep = ((t.ds==ds)&(t.h!=v)).to_numpy()
        assert set(t.person[keep]).isdisjoint(t.person.iloc[take])
        for axes,width in ((3,32),(6,64)):
            if only_six and axes==3:
                continue
            clf = ce.train.ExtraTreesClassifier(n_estimators=128,min_samples_leaf=5,criterion="entropy",
                         class_weight="balanced",max_features=8,random_state=7201,n_jobs=4)
            clf.fit(features[keep,:width],t.action.values[keep])
            np.testing.assert_array_equal(clf.classes_,np.arange(5))
            models[ds,v,axes] = clf.set_params(n_jobs=1)
    return models


def targets(t,stream,models,weights0,verify):
    ids,six = stream[1],stream[-1]
    x = np.concatenate([ce.train.teacher_features(block) for block in np.array_split(six,24)])
    f = t.iloc[ids].reset_index(drop=True)
    y = f.action.values
    slices = f.groupby(["ds","h"]).indices
    one = np.eye(5,dtype="float32")[y]
    ls = .9*one+.02
    labels = dict(CE=one,LS10=ls)
    diag = {}
    for axes in (3,6):
        e = np.full((len(f),5),np.nan)
        for (ds,v),ix in slices.items():
            prob = models[ds,v,axes].predict_proba(x[ix,:axes//3*32])
            e[ix] = ce.train.soften(prob.astype("float32"))
        assert np.isfinite(e).all()
        for ds,ix in f.groupby("ds").indices.items():
            diag[f"oof{axes}_{ds}"] = np.average(e[ix].argmax(1)==y[ix],weights=weights0["equal"][ids[ix]])*100
        for arm,field in ([(f"P{axes}","person")] if axes==3 else [("P6","person"),("Fold","h")]):
            owner = f.groupby(["ds",field]).ngroup().to_numpy()
            fr = pd.DataFrame(dict(person=owner,y=y))
            parts = teacher_parts(e,fr)
            g = owner*5+y
            q = None
            for case,w0 in weights0.items():
                w = w0[ids]
                if q is None or verify:
                    new = projected(parts,fr,w)[0].astype("float32")
                    if q is not None:
                        np.testing.assert_allclose(new,q,rtol=0,atol=1e-7)
                    q = new
                err = max(abs(np.bincount(g,w*diff)/np.bincount(g,w)).max() for diff in (q.astype(float)-ls.astype(float)).T)
                assert err<1e-6 and q.min()>0 and abs(q.sum(1,dtype=float)-1).max()<2e-7
                diag[case+"_"+arm+"_err"] = err
            labels[arm] = q
    assert list(labels)==ARMS
    return labels,diag


def trial(t,raw,query,models,h,seed,epochs,verify):
    stream = present(raw,epochs,h,seed,True)
    ids,sizes = stream[1:3]
    w0 = weights(t)
    labels,diag = targets(t,stream,models,w0,verify)
    steps = len(sizes)//epochs
    objectives = {}
    starts = np.r_[0,sizes.cumsum()[:-1]]
    audit = {}
    for case in PLAN:
        w = w0[case][ids]*steps
        mass = np.add.reduceat(w,starts)
        np.testing.assert_allclose(mass.reshape(epochs,steps).mean(1),1.,atol=1e-10)
        for arm,q in labels.items():
            name = case+"_"+arm
            objectives[name] = (q,w)
            j = mass.argmax()
            where = ids[starts[j]:starts[j]+sizes[j]]
            row = t.iloc[where[np.argmax(w0[case][where])]]
            audit[name] = dict(h=h,seed=seed,case=case,arm=arm,steps=len(sizes),epochs=epochs,
                               peak_mass=mass.max(),peak_ds=row.ds,peak_action=row.action,
                               peak_coef=w.max(),mass_std=mass.std())
    states = {}
    z,logs = fit(stream,query,objectives,verify,states)
    for name,log in logs.items():
        step = log["grad_step"]
        where = ids[starts[step]:starts[step]+sizes[step]]
        coef = w0[audit[name]["case"]][where]
        row = t.iloc[where[np.argmax(coef)]]
        audit[name].update(log,grad_peak_ds=row.ds,grad_peak_person=row.person,grad_peak_action=row.action)
    return z,states,pd.DataFrame(audit.values()),dict(h=h,seed=seed,**diag)


def main(cache):
    table,raw,ev,query = inputs(cache)
    time0 = perf_counter()
    plan = choose(pd.read_csv(HERE/"validation.csv.gz"))
    pd.testing.assert_frame_equal(plan,pd.read_csv(HERE/"budget.csv"))
    features = ce.train.teacher_features(raw)
    print(torch.cuda.get_device_name(),plan,flush=True)
    out = HERE/"runs"
    out.mkdir(exist_ok=True)
    for h in range(4):
        keep = (table.h!=h).to_numpy()
        held = (ev.h==h).to_numpy()
        t = table[keep].reset_index(drop=True)
        assert not set(zip(t.ds,t.person)) & set(zip(ev.ds[held],ev.person[held]))
        assert set(t.h)==set(range(4))-{h}
        epochs = int(plan.epochs.iat[h])
        models = None
        for seed in SEEDS:
            stem = out/f"f{h}_{seed}"
            if stem.with_suffix(".npz").exists():
                continue
            if models is None:
                models = teachers(t,features[keep])
            verify = seed==SEEDS[0] and h==0
            z,states,log,diag = trial(t,raw[keep],query[held].cuda(),models,h,seed,epochs,verify)
            assert len(z)==15 and all(a.shape==(sum(held),5) for a in z.values())
            torch.save(states,stem.with_suffix(".pt"))
            log.to_csv(stem.with_suffix(".csv"),index=False)
            pd.DataFrame([diag]).to_csv(out/(stem.name+"_targets.csv"),index=False)
            with stem.with_suffix(".tmp").open("wb") as fp:
                np.savez_compressed(fp,index=np.flatnonzero(held),**z)
            stem.with_suffix(".tmp").replace(stem.with_suffix(".npz"))
            print("finished",h,seed,round(perf_counter()-time0,1),"seconds",flush=True)
            if verify:
                print(log.iloc[0],diag,flush=True)


if __name__=="__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        main(Path(sys.argv[1]))
