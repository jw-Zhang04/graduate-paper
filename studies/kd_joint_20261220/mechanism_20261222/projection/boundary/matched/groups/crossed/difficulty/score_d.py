"""Paired held-person scoring. No fitting, checkpoint selection or voting over rotations."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
X = HERE.parent
sys.path.insert(0,str(X.parent))
from readouts import DATA, M, P, SEEDS, INDEX, ACTIONS, LABELS, evaluation, f1, describe

BROAD = ACTIONS[:5]
EDGES = [(0,4),(4,0),(2,3),(3,2),(1,0),(0,1)]
NAMES = [BROAD[i]+"_to_"+BROAD[j] for i,j in EDGES]
PAIRS = ["walk_stairs","sit_stand","run_walk","within_stairs","remaining"]
FIELDS = ["F1","acc","fix","harm","other_fix","other_harm","ls_fix","ls_harm","NLL",*BROAD,*NAMES,*PAIRS]
MODES = ["new","bridge","old"]


def score(ds,mode):
    ev = evaluation(ds,mode!="old")
    k = len(LABELS[ds].split())
    mapping = np.array([BROAD.index("stairs" if a in ("up","down") else a) for a in LABELS[ds].split()])
    name = ("" if mode=="new" else mode+"_")+ds
    check = pd.read_csv(HERE/f"{name}_check.csv")
    assert check[["mean_err","log_err"]].max().max()<1e-6
    from contextlib import ExitStack
    with ExitStack() as stack:
        def opened(folder,tag):
            return stack.enter_context(np.load(folder/f"{tag}.npz"))
        refs = opened(P if mode=="old" else M,ds)
        orig = opened(X,name)
        add = opened(HERE,name)
        if mode=="bridge":
            parent,extra = opened(X,ds),opened(HERE,ds)
        if mode=="new":
            rot = opened(X/"rivals",ds)
        for h,t in ev.groupby("fold"):
            reuse = mode=="bridge" and h not in set(check.h)
            base = orig if mode=="bridge" and not reuse else refs
            sources = parent if reuse else orig
            controls = extra if reuse else add
            def key(seed):
                return f"fold{h}_{seed}_"
            correct = np.stack([base[key(s)+"P2"].argmax(1)==t.y.values for s in SEEDS])
            for si,s in enumerate(SEEDS):
                stem = key(s)
                z = {"P2":base[stem+"P2"],"LS10":base[stem+"LS10"],
                     "R":sources[stem+"Residual"],"S":sources[stem+"Shrink"],
                     "RD":controls[stem+"RD"],"SD":controls[stem+"SD"]}
                if mode=="new":
                    for arm,src in (("R","Residual"),("S","Shrink")):
                        for j in range(1,k-1):
                            z[f"{arm}rot{j}"] = rot[stem+src+str(j)]
                anchors = correct[si]
                ls = z["LS10"].argmax(1)==t.y.values
                others = (correct.sum(0)-anchors)/(len(SEEDS)-1)
                for a,logits in z.items():
                    assert logits.shape==(len(t),k) and np.isfinite(logits).all()
                    pred = logits.argmax(1)
                    nll = np.logaddexp.reduce(logits.astype(float),axis=1)-logits[np.arange(len(t)),t.y.values]
                    for u,ix in t.groupby("person").indices.items():
                        y,v = t.y.values[ix],pred[ix]
                        by,bv = mapping[y],mapping[v]
                        ok,ref,q = y==v,anchors[ix],others[ix]
                        rates = [100*x.mean() for x in (ok,ok&~ref,~ok&ref,ok*(1-q),~ok*q,
                                                       ok&~ls[ix],~ok&ls[ix])]
                        errors = [100*(bv[by==i]==j).mean() for i,j in EDGES]
                        # Negative errors per ALL windows. Differences add to native accuracy.
                        counts = [np.sum((by==i)&(bv==j)) for i,j in EDGES]
                        parts = [*np.reshape(counts,(3,2)).sum(1),np.sum((by==bv)&~ok)]
                        parts.append((~ok).sum()-sum(parts))
                        assert min(parts)>=0
                        yield [ds,h,u,s,a,f1(y,v,k).mean(),*rates,nll[ix].mean(),*f1(by,bv,5),
                               *errors,*(-100*np.array(parts)/len(y))]


def analysis(mode):
    data = pd.DataFrame((r for ds in DATA for r in score(ds,mode)),columns=INDEX+["arm",*FIELDS])
    assert not data.duplicated(INDEX+["arm"]).any()
    # Each shifted model is scored separately. Average its metrics within matched cells.
    data["arm"] = data.arm.str.replace(r"(?<=rot)[1-4]$", "", regex=True)
    data = data.groupby(INDEX+["arm"])[FIELDS].mean().reset_index()
    assert len(data)==112*6*(8 if mode=="new" else 6)
    previous = pd.read_csv(X/f"{mode}_people.csv.gz")
    shared = ["F1","acc",*BROAD,*NAMES]
    old = previous[previous.arm.isin(["Residual","Shrink","P2","LS10"])].copy()
    assert len(old)==112*6*4
    old.arm = old.arm.replace({"Residual":"R","Shrink":"S"})
    idx = INDEX+["arm"]
    now = data[data.arm.isin(old.arm)].set_index(idx).sort_index()
    pd.testing.assert_frame_equal(now[shared],old.set_index(idx).sort_index()[shared],atol=1e-7,rtol=0,check_dtype=False)
    x = {a:g.set_index(INDEX)[FIELDS].sort_index() for a,g in data.groupby("arm")}
    if mode=="new":
        rotated = pd.read_csv(X/"rivals"/"new_levels.csv").set_index(["arm","ds"])
        for a,tag in (("Rrot","Residual_perm"),("Srot","Shrink_perm")):
            vals = x[a].groupby(level="ds").mean()
            np.testing.assert_allclose(vals[["F1","acc"]],rotated.loc[tag].loc[vals.index,["F1","acc"]],atol=1e-7,rtol=0)
    ref = x["P2"].acc
    other = (ref.groupby(level=["ds","person"]).transform("sum")-ref)/(len(SEEDS)-1)
    for u in x.values():
        np.testing.assert_allclose(u[PAIRS].sum(axis=1),u.acc-100,atol=1e-10)
        np.testing.assert_allclose(u.acc-ref,u.fix-u.harm,atol=1e-10)
        np.testing.assert_allclose(u.acc-other,u.other_fix-u.other_harm,atol=1e-10)
        np.testing.assert_allclose(u.acc-x["LS10"].acc,u.ls_fix-u.ls_harm,atol=1e-10)
    pairs = "R-S RD-SD R-RD S-SD RD-P2 SD-P2 R-P2 S-P2 RD-LS10 SD-LS10 R-LS10 S-LS10 P2-LS10".split()
    if mode=="new":
        pairs += "R-Rrot S-Srot Rrot-RD Srot-SD".split()
    diff = {p:x[p.split("-")[0]]-x[p.split("-")[1]] for p in pairs}
    diff["rival_gap"] = diff["R-RD"]-diff["S-SD"]
    np.testing.assert_allclose(diff["rival_gap"]+diff["RD-SD"],diff["R-S"],atol=1e-10)
    scores,stats = [],[]
    for term,u in {**x,**diff}.items():
        local = u.groupby(level="ds").mean()
        local.loc["All"] = local.mean()
        scores.append(local.reset_index().assign(mode=mode,term=term))
        if term in diff:
            stats.append(describe(u.reset_index(),FIELDS).assign(mode=mode,term=term))
    return data.assign(mode=mode),pd.concat(scores),pd.concat(stats)


if __name__=="__main__":
    for file,tables in zip(["people.csv.gz","scores.csv","intervals.csv"],zip(*(analysis(mode) for mode in MODES))):
        frame = pd.concat(tables,ignore_index=True)
        frame.to_csv(HERE/file,index=False,float_format="%.11g")
        print(file,len(frame))
        if file=="scores.csv":
            print(frame.query("ds=='All' and term in ['R-S','RD-SD','R-RD','S-SD','RD-P2','SD-P2','RD-LS10','SD-LS10']")[["mode","term",*FIELDS[:6]]].round(4).to_string(index=False))
