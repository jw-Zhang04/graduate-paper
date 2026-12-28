"""First-stage supplemental inner runs. No outer scoring or parameter selection."""
from itertools import combinations
from time import perf_counter

import numpy as np

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assumption_review_20261228"))
from controlled import FOLDS, base, ce, tc, controls, forest, load, rows, torch
from inner_fit import SEEDS_IN

OUT = HERE/"inner"/"supplement"
LENGTHS = {"KU": (1200,2400), "AICOS": (600,1200)}
WIDTHS = (.5,1,2)
ARMS = ("CE","LS10","Mass")


def fit(ds,a,b,seed,t,x,raw,v,test,teachers):
    key = 20 + 10*a + b
    k = t.y.nunique()
    short,long = LENGTHS[ds]
    full = tc.streams(x,key,seed,long,k)
    teacher = tc.supervise(t,raw,{a:teachers[b], b:teachers[a]},key,seed,full)
    query = torch.cat([x.cuda(),test])
    archive = dict(train_person=t.person.values, train_y=t.y.values, val_person=v.person.values,
                   val_y=v.y.values, val_fold=v.fold.values, widths=WIDTHS, arms=ARMS)
    for n in (short,long):
        ids = full[1][0][:n].cpu().numpy()
        e = teacher[:ids.size]
        _,w,one,beta = rows(t,ids,e)
        mass,lam,_ = controls(e,one,w,beta)
        q = dict(Hard=one.astype("float32"),LS10=(.9*one+.1/k).astype("float32"),Mass=mass["Mass"])
        archive[f"lambda_{n}"] = lam
        rate = .003*(.55+.45*np.cos(np.pi*np.arange(n)/(n-1)))
        assert np.unique(ids).size == len(t) and np.isclose(rate[-1],.0003)
        for width in WIDTHS:
            net,items,rng = full if width==1 else tc.streams(x,key,seed,n,k,width=width)
            assert all(torch.equal(items[i][:n],full[1][i][:n]) for i in (0,1))
            sched = net,[items[0][:n],items[1][:n],items[2][:n],torch.tensor(rate,device="cuda",dtype=torch.float32)],rng
            history = torch.full((n,),float("nan"),device="cuda")

            def objective(tag,z,i,y,weight,targets):
                loss,extra = base.soft_ce(tag,z,i,y,weight,targets)
                # solve indexes each batch by consecutive presentation ID during graph replay.
                history.index_copy_(0,i[:1]//96,loss.detach().reshape(1))
                return loss,extra

            def save(label,model,j):
                prefix = f"{n}_{width}_{'CE' if label=='Hard' else label}"
                z = base.predict(model,query).astype(float)
                prob = np.exp(z-np.logaddexp.reduce(z,axis=1)[:,None])
                archive[f"{prefix}_p{j}"] = prob
                if j==4:
                    losses = history.cpu().numpy().copy()
                    assert np.isfinite(losses).all() and losses.min()>0
                    archive[prefix+"_loss"] = losses
                    history.fill_(float("nan"))

            obs = {j*n//4:lambda label,model,j=j:save(label,model,j) for j in (1,2,3,4)}
            _,final,_,_ = tc.solve(x,t,test,key,seed,n,q,presentations=sched,criterion=objective,
                                   width=width,observers=obs)
            for arm,z in final.items():
                saved = archive[f"{n}_{width}_{'CE' if arm=='Hard' else arm}_p4"][len(t):]
                np.testing.assert_array_equal(saved.argmax(1),z.argmax(1))
    return archive


def run(ds):
    d,raw,x,ev,query = load(ds)
    features = ce.train.teacher_features(raw)
    teachers = {i:forest(d[d.fold==i],features[d.fold==i]) for i in FOLDS}
    for a,b in combinations(FOLDS,2):
        keep,val = d.fold.isin([a,b]).values,~ev.fold.isin([a,b]).values
        t,v = d[keep].reset_index(drop=True),ev[val].reset_index(drop=True)
        assert set(t.person).isdisjoint(v.person) and t.groupby("person").fold.nunique().max()==1
        for seed in SEEDS_IN:
            dest = OUT/f"{ds}_{a}{b}_{seed}.npz"
            if dest.exists():
                continue
            start = perf_counter()
            result = fit(ds,a,b,seed,t,x[keep],raw[keep],v,query[val].cuda(),teachers)
            tmp = dest.with_suffix(".partial.npz")
            np.savez_compressed(tmp,**result)
            tmp.replace(dest)
            print(dest.name,"18 fits",round(perf_counter()-start,1),"s",flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True,parents=True)
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in LENGTHS:
            run(ds)
    torch.cuda.synchronize()
