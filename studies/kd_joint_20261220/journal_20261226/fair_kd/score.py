"""CPU evaluation from saved logits only. Original native decisions precede the stair merge."""
from contextlib import ExitStack
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
K = HERE.parents[1]
M = K/"mechanism_20261222/projection/boundary/matched"
G = M/"groups"
X = G/"crossed"
R = X/"rivals"
LABELS = {"KU":"down up walk run stand sit","MOT":"down up walk run stand sit",
          "WISDM":"walk run stairs sit stand","AICOS":"walk run up down sit stand"}
SEEDS = (9101,9102,9103,9201,9202,9203)
ID = ["ds","h","person","seed"]
ACTIONS = ["walk","run","sit","stand","stairs"]
MEASURES = ["F1","acc","NLL","move","fix","harm","ce_move","ce_fix","ce_harm",*ACTIONS,
            "stairs_native","walk_stairs","stairs_walk","stairs_recall","stairs_precision"]
COMMON = {"CE":R,"LS10":M,"KD25":R,"KD50":R,"DKD25":R,"DKD50":R,"DIST":R,
          "Fold":M,"Dose":M,"P2":M,"Signal":G,"Residual":X,"Shrink":X,
          "Raw50":HERE/"common","Mass":HERE/"common"}


def metrics(y,z,ls,ce,names):
    p = z.argmax(1)
    k = len(names)
    mat = np.bincount(k*y+p,minlength=k*k).reshape(k,k)
    count = mat.sum(0)+mat.sum(1)
    assert mat.sum(1).min()>0
    f = 200*mat.diagonal()/count
    v = dict(zip(names,f))
    st = [i for i,a in enumerate(names) if a in ("up","down","stairs")]
    w = names.index("walk")
    tp = mat[np.ix_(st,st)].sum()
    ntrue, npred = mat[st].sum(),mat[:,st].sum()
    z = z.astype(float)
    v.update(F1=f.mean(),acc=100*(p==y).mean(),
             NLL=(np.logaddexp.reduce(z,axis=1)-z[np.arange(len(y)),y]).mean(),
             stairs=200*tp/count[st].sum(),stairs_native=f[st].mean(),
             walk_stairs=100*mat[w,st].sum()/mat[w].sum(),
             stairs_walk=100*mat[st,w].sum()/ntrue,
             stairs_recall=100*tp/ntrue,stairs_precision=100*tp/max(npred,1))
    for pref,ref in (("",ls),("ce_",ce)):
        v[pref+"move"] = 100*(p!=ref).mean()
        v[pref+"fix"] = 100*((p==y)&(ref!=y)).mean()
        v[pref+"harm"] = 100*((p!=y)&(ref==y)).mean()
        assert abs(v["acc"]-100*(ref==y).mean()-v[pref+"fix"]+v[pref+"harm"])<1e-9
    return v


def manifest(ds):
    data = (K/"independent_20261222/results/evaluation.csv" if ds=="AICOS" else
            K/"selection/results"/ds/"evaluation.csv.gz")
    ev = pd.read_csv(data)
    parts = pd.read_csv(M/"folds.csv").query("ds==@ds").set_index("person")
    np.testing.assert_array_equal(ev.person.map(parts.old),ev.fold)
    ev["h"] = ev.person.map(parts.fold)
    assert ev.h.notna().all()
    return ev


def read(mode,ds):
    ev = manifest(ds)
    with ExitStack() as ctx:
        if mode=="common":
            files = {p:ctx.enter_context(np.load(p/f"{ds}.npz",allow_pickle=False)) for p in set(COMMON.values())}
        else:
            plan = pd.read_csv(HERE/f"validation/{ds}_locked.csv")
            plan = plan[plan["mode"]==mode]
        for h,t in ev.groupby("h"):
            if mode!="common":
                f = ctx.enter_context(np.load(HERE/f"outer/{ds}_{h}.npz",allow_pickle=False))
                picks = plan[plan.h==h]
                assert len(picks)==picks.arm.nunique()==11
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                if mode=="common":
                    bank = {a:files[p][stem+("SignalFull" if a=="Signal" and stem+"SignalFull" in files[p] else a)]
                            for a,p in COMMON.items()}
                else:
                    bank = {v.arm:f[f"{stem}{v.config}_{v.steps}"] for v in picks.itertuples()}
                assert all(z.shape==(len(t),t.y.nunique()) and np.isfinite(z).all() for z in bank.values())
                yield t,seed,bank


def edges(y,z,names,mode):
    """Exact symmetric F1 accounting on the five common actions."""
    mapping = np.array([ACTIONS.index(n if n not in ("up","down") else "stairs") for n in names])
    def confusion(p):
        return np.bincount(5*mapping[y]+mapping[p],minlength=25).reshape(5,5)
    mats = {a:confusion(pred.argmax(1)) for a,pred in z.items()}
    denom = lambda m:m.sum(0)+m.sum(1)
    f1 = lambda m:200*m.diagonal()/denom(m)
    refs = ["Mass","CE","KD25" if mode=="common" else "KD"]
    for left in ("Residual","P2","Signal"):
        a = mats[left]
        for right in refs:
            b = mats[right]
            bar,den = (f1(a)+f1(b))/2,(denom(a)+denom(b))/2
            change = (a-b).astype(float)
            np.fill_diagonal(change,0)
            miss = -change*((200-bar)/den)[:,None]
            false = -change*(bar/den)[None,:]
            np.testing.assert_allclose(miss.sum(1)+false.sum(0),f1(a)-f1(b),atol=1e-10)
            yield left+"-"+right,np.stack((100*change/a.sum(1)[:,None],miss,false))


def score(mode):
    data,flows = [],[]
    for ds,names in LABELS.items():
        parts = {}
        for t,seed,z in read(mode,ds):
            y = t.y.to_numpy()
            ce,ls = z["CE"].argmax(1),z["LS10"].argmax(1)
            for p,ii in t.groupby("person").indices.items():
                for pair,value in edges(y[ii],{a:v[ii] for a,v in z.items()},names.split(),mode):
                    parts.setdefault(pair,[]).append(value)
                for arm,logits in z.items():
                    val = metrics(y[ii],logits[ii],ls[ii],ce[ii],names.split())
                    data.append(dict(ds=ds,h=t.h.iat[0],person=p,seed=seed,arm=arm,n=len(ii),**val))
        for pair,values in parts.items():
            change,miss,false = np.mean(values,0)
            for i,u in enumerate(ACTIONS):
                for j,v in enumerate(ACTIONS):
                    if i!=j:
                        flows.append((ds,pair,u,v,change[i,j],miss[i,j],false[i,j]))
    f = pd.DataFrame(data)
    assert not f.duplicated(ID+["arm"]).any()
    assert len(f)==112*6*(len(COMMON) if mode=="common" else 11)
    assert f.query("arm=='CE'").n.sum()==38267*6
    assert f[MEASURES].notna().all().all()
    return f,pd.DataFrame(flows,columns=["ds","contrast","truth","pred","rate_delta","truth_F1","pred_F1"])


def weights(ds,counts,n=12000):
    rng = np.random.default_rng([20261224,22,list(LABELS).index(ds)])
    folds = rng.multinomial(4,[.25]*4,size=n)*counts
    seeds = rng.multinomial(6,[1/6]*6,size=n)
    return ((folds/folds.sum(1,keepdims=True))[:,:,None]*(seeds/6)[:,None,:]).reshape(n,24)


def comparison(f,left,right):
    x = f.xs(left,level="arm")
    y = f.xs(right,level="arm")
    d = x[MEASURES]-y[MEASURES]
    # Match numbers of changed decisions in expectation, separately per person and seed.
    for prefix in ("","ce_"):
        m = prefix+"move"
        n = np.minimum(x[m],y[m])
        for s in ("fix","harm"):
            term = prefix+s
            d[prefix+"eq_"+s] = n*(x[term]/x[m].replace(0,1)-y[term]/y[m].replace(0,1))
        d[prefix+"eq_acc"] = d[prefix+"eq_fix"]-d[prefix+"eq_harm"]
    np.testing.assert_allclose(d.acc,d.fix-d.harm,rtol=0,atol=1e-9)
    draws,avg,folds,byseed,people = [],[],[],[],[]
    for ds,part in d.groupby("ds"):
        counts = part.reset_index().groupby("h").person.nunique().to_numpy()
        v = part.groupby(["h","seed"]).mean().sort_index().to_numpy()
        assert len(v)==24
        draws.append(weights(ds,counts)@v)
        avg.append(part.mean().to_numpy())
        folds.append(v.reshape(4,6,-1).mean(1))
        byseed.append(part.groupby("seed").mean().to_numpy())
        people.append(part.groupby("person").mean().to_numpy())
    low,high = np.quantile(np.mean(draws,axis=0),[.025,.975],axis=0)
    leave = (np.sum(avg,axis=0)-avg)/3
    out = pd.DataFrame(dict(contrast=left+"-"+right,metric=d.columns,delta=np.mean(avg,axis=0),
                           low=low,high=high,omit_min=leave.min(0),omit_max=leave.max(0)))
    for key,a in (("people",np.vstack(people)),("folds",np.vstack(folds)),("libs",np.array(avg)),
                  ("seeds",np.mean(byseed,axis=0)),("lib_seeds",np.vstack(byseed))):
        out[key+"_up"] = (a>1e-9).sum(0)
        out[key+"_down"] = (a< -1e-9).sum(0)
    return out


def report(mode):
    f,flows = score(mode)
    per = f.set_index(ID+["arm"]).sort_index()
    stats = f.groupby(["ds","arm"])[MEASURES].mean()
    avg = stats.groupby("arm").mean()
    levels = pd.concat([stats.reset_index(),avg.reset_index().assign(ds="All")])
    if mode=="common":
        old = pd.read_csv(R/"new_levels.csv").set_index(["ds","arm"])
        cols = ["F1","acc","move","fix","harm","ce_move","ce_fix","ce_harm",*ACTIONS]
        shared = stats.index.intersection(old.index)
        assert len(shared)==48
        np.testing.assert_allclose(stats.loc[shared,cols],old.loc[shared,cols],rtol=0,atol=1e-7)
    cmp = [(a,b) for a in ["Residual","P2","Signal"] for b in avg.index if a!=b]
    cmp += [("Mass","Raw50"),("Mass","CE"),("Mass","LS10")]
    if mode=="common":
        cmp += [("Raw50","KD50"),("Mass","KD25"),("Fold","Mass")]
    else:
        cmp += [(a,"CE") for a in ("KD","DKD","DIST","BT")]
    contrasts = pd.concat([comparison(per,a,b) for a,b in cmp],ignore_index=True)
    if mode=="common":
        old = pd.read_csv(R/"new_contrasts.csv").set_index(["contrast","metric"])
        current = contrasts.set_index(["contrast","metric"])
        shared = old.index.intersection(current.index)
        assert len(shared)>120
        np.testing.assert_allclose(old.loc[shared,["delta","fold_low","fold_high"]],
                                   current.loc[shared,["delta","low","high"]],atol=1e-7,rtol=0)
    dst = HERE/"scores"
    dst.mkdir(exist_ok=True)
    flows.to_csv(dst/f"{mode}_edges.csv",index=False,float_format="%.10g")
    f.to_csv(dst/f"{mode}_people.csv.gz",index=False,float_format="%.11g",compression={"method":"gzip","mtime":0})
    levels.to_csv(dst/f"{mode}_levels.csv",index=False,float_format="%.10g")
    contrasts.to_csv(dst/f"{mode}_pairs.csv",index=False,float_format="%.10g")
    print(mode,len(f))
    print(avg[["F1","acc","move","fix","harm",*ACTIONS]].round(3).to_string())
    print(contrasts[contrasts.contrast.str.startswith("Residual-") & contrasts.metric.eq("F1")]
          [["contrast","delta","low","high","people_up","folds_up","libs_up","seeds_up"]].round(3).to_string(index=False))


if __name__=="__main__":
    for phase in sys.argv[1:] or ("common","step","tuned"):
        report(phase)
