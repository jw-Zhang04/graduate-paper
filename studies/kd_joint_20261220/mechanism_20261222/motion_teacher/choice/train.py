"""Fixed candidate budgets. Selection sees no outer metric."""
import json
from time import perf_counter
from inner import DIR, res, combinations, FOLDS, SEEDS, inputs, torch, pd, np, ce, VIEWS
from allocation import streams, solve, steps, appearances
from train_pairs import projection, transformed
from fit import loss, predict, Student
from regroup.refit import forests

from inner import POINTS, INNER, RECIPES, ARMS


def quarter(tag,z,i,y,w,q):
    hard = res.F.cross_entropy(z,y[i],reduction="none")
    soft = -(q[tag][i]*res.F.log_softmax(z/2,1)).sum(1)
    return (w[i]*(.75*hard+soft)).sum()/w[i].sum(),None


def targets(t,raw,tree,nets,tag,seed,schedule):
    ids,six,view_error = transformed(raw,tag,seed,schedule)
    present = t.iloc[ids].reset_index(drop=True)
    E = {r:np.full((len(ids),6),np.nan,"float32") for r in RECIPES}
    with torch.backends.cudnn.flags(enabled=True,deterministic=True,allow_tf32=True):
        for v,group in present.groupby("fold"):
            ix = group.index
            p = tree[v].predict_proba(ce.train.teacher_features(six[ix]))
            E["tree"][ix] = ce.train.soften(p.astype("float32"))
            x = res.tensor(six[ix])
            E["deep"][ix] = res.soften([res.predict(m,x) for m in nets[v]])
    assert not torch.backends.cudnn.allow_tf32
    assert all(q.min()>0 and abs(q.sum(1,dtype=float)-1).max()<2e-7 for q in E.values())
    audit = dict(view_error=view_error)
    if tag<4:
        stem = f"fold{tag}_{seed}.npz"
        n = steps("MOT",tag)*96
        with np.load(VIEWS/"MOT"/stem) as old,np.load(res.DEST/"MOT"/stem) as deep:
            np.testing.assert_array_equal(ids[:n],old["ids"])
            np.testing.assert_array_equal(E["tree"][:n],old["q_syncE"])
            err = abs(E["deep"][:n]-deep["q_E"])
            assert err.max()<5e-4 and (err.max(1)>0).sum()<=3*512
            audit.update(prefix_delta=float(err.max()),different_rows=int((err.max(1)>0).sum()))
    return ids,E,audit


def evaluate(t,ref,query,tag,s,n,schedule,e,first):
    init,items,rng = schedule
    sub = init,[x[:n] for x in items],rng
    ids = sub[1][0].flatten().cpu().numpy()
    pres,_,w = appearances(t,ids)
    q,check = {},{}
    for r in RECIPES:
        q[r+"E"] = e[r][:len(ids)]
        q[r+"P"],check[r] = projection(pres,q[r+"E"],w)
    states,z = {},{}
    for suffix,objective in [("",loss),("25",quarter),("50",loss)]:
        labels = {k+suffix:v for k,v in q.items()} if suffix else {"CE":None}
        a,b,_,audit = solve(ref,t,query,tag,s,n,labels,first,presentations=sub,criterion=objective)
        states.update(a)
        z.update(b)
        if first:
            assert audit["matches_eager"]
            check[suffix or "CE"] = audit
    assert list(states)==list(z)==ARMS
    if tag<4 and n==steps("MOT",tag):
        with np.load(VIEWS/"MOT"/f"fold{tag}_{s}.npz") as old:
            for arm,oldarm in {"CE":"CE","treeE50":"syncE","treeP50":"syncPG"}.items():
                np.testing.assert_array_equal(z[arm],old[oldarm])
        check["replay"] = True
    return states,z,check


def fit(outer):
    start = perf_counter()
    if outer:
        from choose import locked
        locked()
    root = DIR/("outer" if outer else "inner")
    root.mkdir(exist_ok=True)
    d,x,six,test,ev,_ = inputs("MOT")
    def normalized(t,signal):
        return torch.from_numpy(ce.worker_args(t.assign(**{"eval":False}),signal,{})[0])
    signals,queries = normalized(d,x),normalized(test,ev)
    seeds = SEEDS if outer else INNER
    for held in combinations(FOLDS,1 if outer else 2):
        tag = held[0] if outer else 10+10*held[0]+held[1]
        name = "".join(map(str,held))
        mask = ~d.fold.isin(held).to_numpy()
        val = test.fold.isin(held).to_numpy()
        t = d[mask].reset_index(drop=True)
        ref,query = signals[mask],queries[val].cuda()
        assert set(t.person)==set(test[~val].person) and set(t.person).isdisjoint(test[val].person)
        if outer:
            seen = queries[~val].cuda()
            net = Student("motion",6).cuda()
        tree,ledger = forests(t,six[mask],test[val])
        for row in ledger:
            del row["h"]  # The possibly two excluded folds are recorded as held.
            row["v"] = int(row["v"])
        nets = {v:res.ensemble(d,tuple(sorted((*held,v)))) for v in tree}
        for s in seeds:
            file = root/f"fold{name}_{s}"
            marker = file.with_suffix(".json")
            if marker.exists():
                assert all(file.with_suffix(ext).is_file() for ext in (".npz",".pt"))
                continue
            schedule = streams(ref,tag,s,600,6)
            ids,E,audit = targets(t,six[mask],tree,nets,tag,s,schedule)
            rec = dict(held=held,tag=tag,seed=s,ledger=ledger,**audit)
            weights,outputs = {},{}
            for n in POINTS:
                first = s==seeds[0] and held[0]==0 and (outer or held[1]==1) and n==150
                states,z,check = evaluate(t,ref,query,tag,s,n,schedule,E,first)
                rec[n] = check
                for arm,v in states.items():
                    key = f"{arm}_{n}"
                    weights[key] = v
                    outputs[key] = z[arm]
                    if outer:
                        net.load_state_dict(v)
                        outputs["fit_"+key] = predict(net,seen)
            report = json.dumps(rec,indent=2)
            if file.with_suffix(".npz").is_file():
                with np.load(file.with_suffix(".npz")) as old:
                    for k,data in outputs.items():
                        np.testing.assert_array_equal(data,old[k])
            torch.save(weights,file.with_suffix(".pt"))
            np.savez(file.with_suffix(".npz"),ids=ids,**E,**outputs)
            marker.write_text(report+"\n")
            print(name,s,len(weights),round(perf_counter()-start,1),flush=True)


if __name__=="__main__":
    import sys
    assert sys.argv[1] in ("inner","outer")
    res.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        fit(sys.argv[1]=="outer")
    torch.cuda.synchronize()
