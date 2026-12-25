"""One paired intervention at teacher scoring, keeping the fitted trees fixed."""
from pathlib import Path
from time import perf_counter
import sys
OUT = Path(__file__).resolve().parent
M = OUT.parent
sys.path.insert(0, str(M))
from mix_fit import teachers, SEEDS, inputs, weights, present, fit, projected, teacher_parts, ce, torch, base, np, pd


def permute(t, ids, h, seed):
    # One stable donor per original window. Each epoch uses the corresponding augmented view.
    donor = np.arange(len(t))
    rng = np.random.default_rng([1225,h,seed])
    for block in t.groupby(["ds","person","y"]).indices.values():
        order = rng.permutation(block)
        donor[order] = np.roll(order,1)
    ix = ids.reshape(-1,len(t))
    swap = np.take_along_axis(ix.argsort(1), donor[ix], axis=1)
    swap = (swap+np.arange(len(ix))[:,None]*len(t)).ravel()
    np.testing.assert_array_equal(ids[swap],donor[ids])
    np.testing.assert_array_equal(np.sort(swap),np.arange(len(ids)))
    groups = t.groupby(["ds","person","y"]).ngroup().values
    np.testing.assert_array_equal(groups,groups[donor])
    assert ((donor==np.arange(len(t)))==(np.bincount(groups)[groups]==1)).all()
    return swap


def trial(t,raw,query,models,h,seed,epochs):
    stream = present(raw,epochs,h,seed,True)
    _,ids,sizes,_,_,six = stream
    w = weights(t)["equal"][ids]
    f = t.iloc[ids].reset_index(drop=True)
    y = f.action.values
    owner = f.groupby(["ds","person"]).ngroup().to_numpy()
    frame = pd.DataFrame(dict(person=owner,y=y))
    x = np.concatenate([ce.train.teacher_features(b) for b in np.array_split(six,24)])
    swap = permute(t,ids,h,seed)
    np.testing.assert_array_equal(w,w[swap])
    verify = h==0 and seed==SEEDS[0]
    history = pd.read_csv(M/"runs"/f"f{h}_{seed}_targets.csv").iloc[0]
    objectives, stats = {}, []
    for arm in ["original","shuffle"]:
        if arm=="shuffle":
            x[:,32:] = x[swap,32:]
        e = np.empty((len(x),5),float)
        for pair,ix in f.groupby(["ds","h"]).indices.items():
            prob = models[(*pair,6)].predict_proba(x[ix])
            e[ix] = ce.train.soften(prob.astype("float32"))
        q,_,ls,err = projected(teacher_parts(e,frame),frame,w)
        q=q.astype("float32")
        for ds,ix in f.groupby("ds").indices.items():
            def mean(v):
                return np.average(v,weights=w[ix])
            acc=100*mean(e[ix].argmax(1)==y[ix])
            if arm=="original":
                np.testing.assert_allclose(acc,history["oof6_"+ds],atol=1e-7)
            stats.append(dict(h=h,seed=seed,ds=ds,arm=arm,teacher=acc,mean_err=err,
                          unchanged_pct=100*mean(ids[ix]==ids[swap[ix]]),
                          energy=mean(np.square(q[ix]-ls[ix]).sum(1))))
        if arm=="shuffle" or verify:
            objectives[arm]=(q,w*(len(sizes)//epochs))
    state={}
    z,log=fit(stream,query,objectives,verify,state)
    if verify:
        with np.load(M/"runs"/f"f{h}_{seed}.npz") as old:
            diff=abs(z["original"]-old["equal_P6"]).max()
            print("replay maximum difference",diff,flush=True)
            assert diff<1e-4
    return state["shuffle"],z["shuffle"],pd.DataFrame(stats),log["shuffle"]


def main():
    table,raw,ev,query=inputs(M/"_local_windows.npz")
    feats=ce.train.teacher_features(raw)
    budget=pd.read_csv(M/"budget.csv").set_index("h")
    start=perf_counter()
    out=OUT/"runs"
    out.mkdir(exist_ok=True)
    for h in range(4):
        take=(table.h!=h).to_numpy()
        held=(ev.h==h).to_numpy()
        t=table[take].reset_index(drop=True)
        assert set(zip(t.ds,t.person)).isdisjoint(zip(ev.ds[held],ev.person[held]))
        models=None
        for s in SEEDS:
            stem=out/f"f{h}_{s}"
            if stem.with_suffix(".npz").exists():
                continue
            if models is None:
                models=teachers(t,feats[take],only_six=True)
            state,z,diag,log=trial(t,raw[take],query[held].cuda(),models,h,s,int(budget.loc[h,"epochs"]))
            assert np.isfinite(z).all() and z.shape==(sum(held),5)
            torch.save(state,stem.with_suffix(".pt"))
            diag.assign(**{"shuffle_"+k:v for k,v in log.items()}).to_csv(stem.with_suffix(".csv"),index=False)
            with stem.with_suffix(".tmp").open("wb") as fp:
                np.savez_compressed(fp,index=np.flatnonzero(held),shuffle=z)
            stem.with_suffix(".tmp").replace(stem.with_suffix(".npz"))
            print(h,s,round(perf_counter()-start,1),flush=True)


if __name__=="__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
