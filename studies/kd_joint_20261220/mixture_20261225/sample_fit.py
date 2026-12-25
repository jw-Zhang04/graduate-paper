"""Confirm only the prespecified walking pressure and its matched balanced baseline."""
from time import perf_counter
from signals import HERE,Path,sys,inputs,torch,base,ce,projected,teacher_parts,np,pd
from engine import present,fit,PLAN
from mix_fit import SEEDS,teachers

CONDITIONS = ["equal","walk80"]
ARMS = ["CE","LS10","P6"]


def draws(t,q,h,seed,epochs,*,per_epoch=None):
    n = len(t) if per_epoch is None else per_epoch
    rng = np.random.default_rng([seed,h,2625])
    strata = t.groupby(["ds","action","person"]).indices
    cells = {k:[v for j,v in strata.items() if j[:2]==k] for k in q.stack().index}
    desired = q.stack().to_numpy()*n
    quota = np.floor(desired).astype(int)
    quota[np.argsort(quota-desired,kind="stable")[:n-quota.sum()]] += 1
    assert quota.sum()==n and abs(quota-desired).max()<1
    all_ids,coverage = [],[]
    for epoch in range(epochs):
        batch = []
        for cell,size in zip(cells.values(),quota):
            for j,ix in enumerate(cell):
                # Rotate remainders so a small group does not always receive the extra draw.
                need = size//len(cell)+int((j-epoch*(size%len(cell)))%len(cell)<size%len(cell))
                repeat,left = divmod(need,len(ix))
                batch.extend([np.tile(ix,repeat),rng.permutation(ix)[:left]])
        ids = rng.permutation(np.concatenate(batch))
        actual = t.iloc[ids].groupby(["ds","action"]).size().reindex(q.stack().index).to_numpy()
        np.testing.assert_array_equal(actual,quota)
        all_ids.append(ids)
        coverage.append(np.unique(ids).size/len(t))
    ids = np.concatenate(all_ids)
    counts = np.bincount(ids,minlength=len(t))
    visits = t.iloc[ids].groupby(["ds","action","person"]).size()
    assert len(visits)==len(strata) and visits.min()>=1
    return ids,dict(epoch_cover=np.mean(coverage),cover=np.mean(counts>0),max_repeat=counts.max(),
                    one_group=(visits==1).sum(),min_group=visits.min(),quota_err=abs(quota-desired).max()/n)


def trial(t,raw,test,pool,h,seed,epochs,case):
    ids,audit = draws(t,PLAN[case],h,seed,epochs)
    stream = present(raw,epochs,h,seed,True,draws=ids)
    frame = t.iloc[ids].reset_index(drop=True)
    x = np.concatenate([ce.train.teacher_features(b) for b in np.array_split(stream[-1],24)])
    e = np.full((len(x),5),np.nan)
    for (ds,v),ix in frame.groupby(["ds","h"]).indices.items():
        e[ix] = ce.train.soften(pool[ds,v,6].predict_proba(x[ix]).astype("float32"))
    fr = pd.DataFrame(dict(person=frame.groupby(["ds","person"]).ngroup(),y=frame.action))
    parts = teacher_parts(e,fr)
    w = np.full(len(ids),len(stream[2])/len(ids))
    q,_,ls,err = projected(parts,fr,w)
    assert err<1e-6
    objectives = {k:(v.astype("float32"),w) for k,v in zip(ARMS,(parts[0],ls,q))}
    z,_ = fit(stream,test,objectives)
    return z,dict(h=h,seed=seed,case=case,steps=len(stream[2]),err=err,**audit)


def run(cache):
    table,raw,ev,query = inputs(cache)
    plan = pd.read_csv(HERE/"budget.csv").set_index("h")
    features = ce.train.teacher_features(raw)
    out = HERE/"sampling"
    out.mkdir(exist_ok=True)
    start = perf_counter()
    for h in range(4):
        keep = (table.h!=h).to_numpy()
        held = (ev.h==h).to_numpy()
        t = table[keep].reset_index(drop=True)
        pool = teachers(t,features[keep],only_six=True)
        for seed in SEEDS:
            path = out/f"f{h}_{seed}.npz"
            if path.exists():
                continue
            preds,stats = {},[]
            for case in CONDITIONS:
                z,log = trial(t,raw[keep],query[held].cuda(),pool,h,seed,int(plan.loc[h,"epochs"]),case)
                preds.update({case+"_"+k:v for k,v in z.items()})
                stats.append(log)
            with path.with_suffix(".tmp").open("wb") as buf:
                np.savez_compressed(buf,index=np.flatnonzero(held),**preds,
                                    **{"audit_"+k:v.to_numpy(dtype=str if k=="case" else None)
                                       for k,v in pd.DataFrame(stats).items()})
            path.with_suffix(".tmp").replace(path)
            print("draws",h,seed,round(perf_counter()-start,1),stats if (h,seed)==(0,9101) else "",flush=True)


if __name__=="__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        run(Path(sys.argv[1]))
