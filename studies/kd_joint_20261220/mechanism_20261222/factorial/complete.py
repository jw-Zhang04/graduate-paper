"""Fill the original person x window design on exactly the same synchronized teacher scores."""
from pathlib import Path
from time import perf_counter
import json
import sys

DIR = Path(__file__).resolve().parent
MOT = DIR.parent/"motion_teacher"
sys.path[:0] = [str(DIR.parent),str(MOT),str(MOT/"choice")]
from allocation import (PANELS, VIEWS, SEEDS, steps, streams, solve, total, appearances, np, pd, torch)
from fit_allocation import setup, batches
from choice.train import quarter, loss
from choice.choose import locked
from train_pairs import projection
from response import prob, log_softmax

OUT = DIR/"results"
SETS = {**PANELS,"strong":"MOT"}


def complete(t,g,w,e,p):
    y = t.y.to_numpy()
    ix = np.arange(len(y)),y
    def project_to(mass):
        r = mass.astype(float)
        r[ix] = 0
        r *= ((1-e[ix].astype(float))/r.sum(1))[:,None]
        r[ix] = e[ix]
        return r.astype("float32")
    v = t.groupby(["fold","y"]).ngroup().to_numpy()
    q = {"E":e,"P":p,"G":project_to(total(e,v,w)[v]),"U":project_to(total(e,g,w)[g]),
         "I":project_to(np.ones_like(e))}
    for a in q.values():
        assert a.min()>0 and abs(a.sum(1,dtype=float)-1).max()<2e-7
        np.testing.assert_array_equal(a[ix],e[ix])
    err = max(abs(total(q[a].astype(float)-q[b],g,w)).max() for a,b in (("U","E"),("G","P")))
    assert err<2e-7
    return q, float(err)


def response(q,z,t,g,w,alpha,pairs=(("U","G"),("E","P"),("P","G"),("E","U"))):
    # At T=2 the logit coefficient of a change d in the soft target is 2*alpha.
    def value(a):
        x = z[a].astype(float)
        return ((1-alpha)*log_softmax(x,1)[np.arange(len(x)),t.y.to_numpy()],log_softmax(x/2,1))
    probs = {k:prob(target) for k,target in q.items()}
    logs = {k:value(k) for k in q}
    def J(a,b):
        hard,soft = logs[b]
        return -w@(hard+4*alpha*(probs[a]*soft).sum(1))/w.sum()
    rows = {}
    for a,b in pairs:
        d = probs[a]-probs[b]
        delta = z[a].astype(float)-z[b]
        mean = total(d,g,w)[g]
        def dot(x):
            return 2*alpha*(w@(x*delta).sum(1))/w.sum()
        B,W = dot(mean),dot(d-mean)
        C = J(b,a)-J(b,b)
        gain = J(a,b)-J(a,a)
        assert abs(gain-(B+W-C))<1e-9
        if (a,b) in (("P","G"),("E","U")):
            assert abs(B)<1e-6
        rows[a+"-"+b] = dict(B=B,W=W,C=C,gain=gain)
    return rows


def labels(panel,h,s,t,regime,n):
    ds = SETS[panel]
    key = f"fold{h}_{s}.npz"
    if regime=="original":
        with np.load(VIEWS/ds/key) as ce:
            base = ce["CE"]
        strong = panel=="strong"
        folder = MOT/"results/MOT" if strong else VIEWS/panel
        a,b = ("E","P") if strong else ("syncE","syncPG")
        with np.load(folder/key) as saved:
            ids = saved["ids"]
            e,p = saved["q_"+a],saved["q_"+b]
            preds = {"CE":base,"E":saved[a],"P":saved[b]}
    else:
        r = "deep" if panel=="strong" else "tree"
        with np.load(MOT/"choice/outer"/key) as saved:
            ids = saved["ids"][:n*96]
            e = saved[r][:len(ids)]
            preds = {a:saved[f"{r}{a}{regime}_{n}"] for a in ("E","P")}
            preds["CE"] = saved[f"CE_{n}"]
        frame,g,w = appearances(t,ids)
        p,_ = projection(frame,e,w)
    return ids,e,p,preds


def fit(panel):
    start = perf_counter()
    ds = SETS[panel]
    budgets = locked().xs("CE",level="arm")
    for h,t,held,x,query in batches(ds):
        for s in SEEDS:
            for regime in (["original","25","50"] if ds=="MOT" else ["original"]):
                n = steps(ds,h) if regime=="original" else int(budgets[h])
                alpha = .25 if regime=="25" else .5
                root = OUT/panel/regime
                root.mkdir(parents=True,exist_ok=True)
                dest = root/f"fold{h}_{s}"
                marker = dest.with_suffix(".json")
                if marker.is_file():
                    assert all(dest.with_suffix(ext).is_file() for ext in (".pt",".npz"))
                    continue
                ids,e,p,old = labels(panel,h,s,t,regime,n)
                if regime=="50" and n==steps(ds,h):
                    assert h==1
                    with np.load(OUT/panel/"original"/(dest.name+".npz")) as prev:
                        for a in old:
                            np.testing.assert_array_equal(prev[a],old[a])
                    continue
                schedule = streams(x,h,s,n,t.y.nunique())
                np.testing.assert_array_equal(schedule[1][0].flatten().cpu().numpy(),ids)
                frame,g,w = appearances(t,ids)
                q,err = complete(frame,g,w,e,p)
                verify = h==0 and s==SEEDS[0]
                states,z,seen,check = solve(x,t,query,h,s,n,q,verify,presentations=schedule,
                                           criterion=quarter if alpha==.25 else loss)
                for a in ("E","P"):
                    np.testing.assert_array_equal(z[a],old[a])
                parts = response(q,seen,frame,g,w,alpha)
                row = dict(panel=panel,h=h,seed=s,regime=regime,step=n,replay=True,error=err,parts=parts,**check)
                torch.save({a:states[a] for a in "IGU"},dest.with_suffix(".pt"))
                np.savez(dest.with_suffix(".npz"),**z,CE=old["CE"])
                marker.write_text(json.dumps(row,indent=2)+"\n")
                print(panel,regime,h,s,round(perf_counter()-start,1),flush=True)


if __name__=="__main__":
    setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for panel in sys.argv[1:] or ["MOT","strong","WISDM","deep","KU"]:
            fit(panel)
    torch.cuda.synchronize()
