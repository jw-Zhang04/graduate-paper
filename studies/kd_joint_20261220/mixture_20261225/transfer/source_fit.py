"""Nested source validation. No external evaluations in this process."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from time import perf_counter
import sys

OUT = Path(__file__).resolve().parent
M = OUT.parent
sys.path.insert(0,str(M))
from sample_fit import (inputs, np, pd, SEEDS, base, torch, draws, present, fit,
                        ce, teachers, teacher_parts, projected)

SOURCES = {"W":["WISDM"], "WM":["WISDM","MOT"]}
INNER = [24101,24102]
STEPS = list(range(300,1801,300))
ARMS = ["LS10","CE","P3","P6","C","Half"]
CACHE = M/"_local_windows.npz"
RUN = OUT/"runs"


def targets(t,stream,pool,gyro_swap=None):
    ids,six = stream[1],stream[-1]
    f = t.iloc[ids].reset_index(drop=True)
    fr = pd.DataFrame(dict(person=f.groupby(["ds","person"]).ngroup(), y=f.action))
    chunks = f.groupby(["ds","h"]).indices
    probs = {a:np.empty((len(f),5),dtype="float32") for a in (3,6)}

    def score(k,dest=None):
        d,h,a = k
        ix = chunks[d,h]
        p = pool[k].predict_proba(x[ix,:a//3*32])
        (probs[a] if dest is None else dest)[ix] = ce.train.soften(p.astype("float32"))

    with ThreadPoolExecutor(4) as jobs:
        x = np.concatenate(list(jobs.map(ce.train.teacher_features,np.array_split(six,32))))
        list(jobs.map(score,pool))
        if gyro_swap is not None:
            x[:,32:] = x[gyro_swap,32:]
            probs[0] = np.empty_like(probs[6])
            list(jobs.map(lambda k: score(k,probs[0]),[k for k in pool if k[2]==6]))
    out = {k:[] for k in ARMS}
    if gyro_swap is not None:
        out["swap"] = []
    w = np.full(len(ids),1/64)
    err = 0.
    for end in STEPS:
        seg = slice((end-300)*64,end*64)
        sub = fr.iloc[seg].reset_index(drop=True)
        for a in ([0,3,6] if gyro_swap is not None else [3,6]):
            parts = teacher_parts(probs[a][seg],sub)
            q,c,ls,e = projected(parts,sub,w[seg])
            err = max(err,e)
            out["P"+str(a) if a else "swap"].append(q)
        out["C"].append(c)
        out["CE"].append(parts[0])
        out["LS10"].append(ls)
        out["Half"].append((q+c)/2)
    obj = {k:(np.concatenate(v).astype("float32"),w) for k,v in out.items()}
    one = obj["CE"][0].astype(bool)
    np.testing.assert_array_equal(obj["Half"][0][one], obj["P6"][0][one])
    g = fr.groupby(["person","y"]).ngroup().to_numpy()
    g += (g.max()+1)*(np.arange(len(g))//(300*64))
    for r in (obj["Half"][0].astype(float)-obj["LS10"][0]).T:
        err = max(err,abs(np.bincount(g,r)/np.bincount(g)).max())
    assert err < 1e-7
    return obj,err


def run(which, center=False):
    start = perf_counter()
    table,raw,_,_ = inputs(CACHE)
    src = SOURCES[which]
    q = pd.DataFrame(1/(5*len(src)),index=src,columns=range(5))
    use = table.ds.isin(src).to_numpy()
    table,raw = table[use].reset_index(drop=True),raw[use]
    features = ce.train.teacher_features(raw)
    dest = RUN/"center" if center else RUN
    dest.mkdir(exist_ok=True,parents=True)
    for n,seeds in [(2,INNER),(3,SEEDS)]:
        if center and n==2:
            continue
        for folds in combinations(range(4),n):
            tag = which+"_"+"".join(map(str,folds))
            mask = table.h.isin(folds).to_numpy()
            t = table[mask].reset_index(drop=True)
            pool = None
            key = int(tag.split("_")[1])+n*1000
            for seed in seeds:
                path = dest/f"{tag}_{seed}.pt"
                if path.exists():
                    continue
                if pool is None:
                    pool = teachers(t,features[mask])
                ids,audit = draws(t,q,key,seed,30,per_epoch=3840)
                stream = present(raw[mask],30,key,seed,True,draws=ids)
                assert len(stream[2])==STEPS[-1] and min(stream[2])==64
                obj,err = targets(t,stream,pool)
                if center:
                    # Student-only change. Teacher targets and presentation identities stay fixed.
                    obj = {k:obj[k] for k in ARMS[:4]}
                    rng = np.random.default_rng([key,seed,25])
                    loc = np.concatenate([3840*i+rng.permutation(3840)[:1920] for i in range(30)])
                    a = stream[3][loc]
                    a = a-a.mean(2,keepdim=True)
                    scale = a.square().mean((1,2),keepdim=True).sqrt()
                    assert scale.min()>0
                    stream[3][loc] = a/scale
                    del a,scale
                snaps = {i:{} for i in STEPS}
                verify = folds==tuple(range(n)) and seed==seeds[0] and (center or n==2)
                _,logs = fit(stream,stream[3][:64].cuda(),obj,verify=verify,checkpoints=snaps)
                assert all(s["conv.1.num_batches_tracked"].item()==i for i,d in snaps.items() for s in d.values())
                info = dict(**audit,mean_err=err,train=len(t),**logs["LS10"])
                pd.DataFrame([info]).to_csv(path.with_suffix(".csv"),index=False)
                torch.save(snaps,path.with_suffix(".tmp"))
                path.with_suffix(".tmp").replace(path)
                del obj,stream,snaps
                print(path.stem,round(perf_counter()-start,1),info if verify else "",flush=True)


if __name__=="__main__":
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        if sys.argv[1:]==["WM","center"]:
            run("WM",center=True)
        else:
            assert len(sys.argv)==2
            run(sys.argv[1])
