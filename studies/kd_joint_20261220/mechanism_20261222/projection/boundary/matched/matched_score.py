"""Paired CPU evaluation. Never use the offline teacher reference for selection."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.special import log_softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from score_boundary import DATA, P, SEEDS, LABELS, manifest, weight_draw, f1

KEY = ["ds","h","person","seed"]
ARMS = ["LS10","Fold","Dose","P2"]
METRICS = "F1 acc NLL Brier fix harm move cosine response difficulty rival raw_cosine raw_response".split()


def align(z, y, r):
    # Center within person and activity and remove the arbitrary logit offset.
    z = z-z.mean(axis=1,keepdims=True)
    for j in np.unique(y):
        z[y==j] -= z[y==j].mean(0)
    k = r.shape[1]
    truth = r[np.arange(len(y)),y]
    difficulty = truth[:,None]*(k*np.eye(k)[y]-1)/(k-1)
    assert abs((difficulty*(r-difficulty)).sum())<1e-8
    dot = (r*z).sum()
    scale = 1000/len(y)
    diff = scale*(difficulty*z).sum()
    return dict(cosine=100*dot/(np.linalg.norm(r)*np.linalg.norm(z)),
                response=scale*dot,difficulty=diff,rival=scale*dot-diff)


def score(ds, parts, ref, direct):
    frame = manifest(ds)
    original = parts is None
    if not original:
        split = parts[parts.ds==ds].set_index("person")
        np.testing.assert_array_equal(frame.person.map(split.old),frame.fold)
        frame["fold"] = frame.person.map(split.fold)
        audit = pd.read_csv(HERE/f"{ds}_audit.csv").set_index(["h","seed"])
        assert len(audit)==24 and audit.index.is_unique
    arms = ["LS10","Fold","P2"] if original else ARMS
    names = LABELS[ds].split()
    k = len(names)
    assert ref.shape==(len(frame),k)
    np.testing.assert_array_equal(np.isfinite(ref),np.isfinite(direct))
    rows, overlap = [], []
    with np.load((P if original else HERE)/f"{ds}.npz") as bank:
        for h,t in frame.groupby("fold"):
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                matched = "Pmatch" if not original and audit.loc[(h,seed),"alpha"]>1 else "P2"
                zs = {a:bank[stem+a].astype(float) for a in set(arms+[matched])}
                assert all(z.shape==(len(t),k) and np.isfinite(z).all() for z in zs.values())
                for u,ix in t.groupby("person").indices.items():
                    meta = dict(ds=ds,h=h,person=u,seed=seed)
                    y = t.y.values[ix]
                    r = ref[t.index.values[ix]]
                    raw = direct[t.index.values[ix]]
                    ok = np.isfinite(r).all(axis=1)
                    assert len(np.unique(y[ok]))==k and np.isnan(r[~ok]).all()
                    p0 = zs["LS10"][ix].argmax(1)
                    baseline = p0==y
                    changes = {}
                    for arm in arms+([] if original else ["Matched"]):
                        label = matched if arm=="Matched" else arm
                        z = zs[label][ix]
                        pred = z.argmax(1)
                        cls = f1(y,pred,k)
                        lp = log_softmax(z,axis=1)
                        fix = ~baseline & (pred==y)
                        harm = baseline & (pred!=y)
                        acc = 100*(pred==y).mean()
                        assert abs(acc-100*baseline.mean()-100*(fix.mean()-harm.mean()))<1e-10
                        changes[arm] = dict(fix=fix,harm=harm)
                        other = align(z[ok],y[ok],raw[ok])
                        rows.append(dict(**meta,arm=arm,windows=len(y),paired=ok.sum(),
                            F1=cls.mean(),acc=acc,NLL=-lp[np.arange(len(y)),y].mean(),
                            Brier=np.square(np.exp(lp)-np.eye(k)[y]).sum(1).mean(),
                            fix=100*fix.mean(),harm=100*harm.mean(),move=100*(pred!=p0).mean(),
                            raw_cosine=other["cosine"],raw_response=other["response"],
                            **align(z[ok],y[ok],r[ok]),**dict(zip(names,cls))))
                    for a,b in (("Matched","Dose"),("P2","Fold")):
                        if b not in changes:
                            continue
                        record = dict(**meta,pair=a+"-"+b)
                        for tag in ("fix","harm"):
                            i,j = changes[a][tag],changes[b][tag]
                            record[tag+"_shared"] = 100*(i&j).mean()
                            record[tag+"_a"] = 100*(i&~j).mean()
                            record[tag+"_b"] = 100*(j&~i).mean()
                        overlap.append(record)
    return pd.DataFrame(rows),pd.DataFrame(overlap)


def effects(scores):
    rng = np.random.default_rng(20261224)
    results = []
    def record(key, pair, df, draws):
        for metric, samples in zip(METRICS, draws):
            x = df[metric]
            u = x.groupby(level=["ds","person"]).mean()
            folds = x.groupby(level=["ds","h"]).mean()
            seeds = x.groupby(level=["ds","seed"]).mean()
            libs = x.groupby(level="ds").mean()
            loo = (libs.sum()-libs)/(len(libs)-1) if len(libs)>1 else libs
            results.append([key,pair,metric,libs.mean(),*np.quantile(samples,[.025,.975]),
                            len(u),(u>1e-9).sum(),(u< -1e-9).sum(),(folds>1e-9).sum(),(folds< -1e-9).sum(),
                            (seeds>1e-9).sum(),(seeds< -1e-9).sum(),loo.min(),loo.max()])
    for a,b in (("P2","LS10"),("P2","Fold"),("Matched","Dose"),("Dose","Fold")):
        if a not in scores.arm.values or b not in scores.arm.values:
            continue
        pair = a+"-"+b
        delta = (scores[scores.arm==a].set_index(KEY)[METRICS] -
                 scores[scores.arm==b].set_index(KEY)[METRICS])
        np.testing.assert_allclose(delta.acc,delta.fix-delta.harm,atol=1e-10)
        np.testing.assert_allclose(delta.response,delta.difficulty+delta.rival,atol=1e-10)
        all_draws = []
        for ds, df in delta.groupby(level="ds"):
            users = weight_draw(rng,df.index.get_level_values("person").nunique())
            seeds = weight_draw(rng,len(SEEDS))
            draws = []
            for m in METRICS:
                x = df[m].unstack("seed")[list(SEEDS)].to_numpy()
                assert x.shape[0]==users.shape[1] and np.isfinite(x).all()
                draws.append(((users@x)*seeds).sum(1))
            record(ds,pair,df,draws)
            all_draws.append(draws)
        record("mean",pair,delta,np.mean(all_draws,axis=0))
    return pd.DataFrame(results,columns=("ds pair metric delta low high n up down folds_up folds_down "
                                       "seeds_up seeds_down omit_min omit_max").split())


def geometry():
    # Error relative to the centered Fold signal u, normalized by ||u||^2 per cell.
    a = pd.concat([pd.read_csv(HERE/f"{ds}_audit.csv") for ds in DATA],ignore_index=True)
    assert len(a)==96 and not a.duplicated(["ds","h","seed"]).any()
    assert a.matches_eager.dropna().sum()==4 and max(a.error.max(),a.match_error.max())<1e-7
    np.testing.assert_allclose(a.Fold**2,a.between**2+a.within**2,rtol=1e-10)
    r2 = (a.within/a.Fold)**2
    x = a.P2/a.within
    a["best_scale"] = r2
    a["best_error"] = 1-r2
    a["p2_error"] = 1+x*x-2*x*a.cosine
    a["dose_error"] = a.best_error+(a.alpha.clip(upper=1)-r2)**2/r2
    a["p2_better"] = a.p2_error<a.best_error
    assert a.p2_error.min()>=0 and a.best_error.min()>=0
    cols = ["alpha","cosine","neg_pct","best_scale","best_error","dose_error","p2_error","p2_better"]
    result = a.groupby("ds")[cols].mean()
    result.loc["mean"] = result.mean()
    return result


def main():
    parts = pd.read_csv(HERE/"folds.csv")
    with np.load(HERE/"offline.npz") as refs:
        scores,overlap = (pd.concat(t,ignore_index=True) for t in zip(*(
            score(ds,parts,refs[ds],refs[ds+"_direct"]) for ds in DATA)))
    assert len(scores)==112*6*5 and not scores.duplicated(KEY+["arm"]).any()
    assert scores.windows.sum()==38267*30 and scores.paired.sum()==38091*30
    assert np.isfinite(scores[METRICS].values).all()
    contrasts = effects(scores)
    # Avoid publishing a fifth row when the norm-matched P2 arm is always P2 itself.
    if scores[scores.arm=="Matched"].drop(columns="arm").reset_index(drop=True).equals(
            scores[scores.arm=="P2"].drop(columns="arm").reset_index(drop=True)):
        scores = scores[scores.arm!="Matched"]
        for tab in (contrasts, overlap):
            tab.loc[tab.pair=="Matched-Dose","pair"] = "P2-Dose"
    levels = scores.groupby(["ds","arm"])[METRICS].mean().reset_index()
    total = levels.groupby("arm")[METRICS].mean().reset_index().assign(ds="mean")
    pd.concat([levels,total]).to_csv(HERE/"levels.csv",index=False)
    geometry().to_csv(HERE/"geometry.csv")
    contrasts.to_csv(HERE/"effects.csv",index=False)
    for name,table in (("people",scores),("events",overlap)):
        table.to_csv(HERE/(name+".csv.gz"),index=False,float_format="%.11g",
                     compression={"method":"gzip","mtime":0})
    print(total.to_string(index=False))


if __name__ == "__main__":
    main()
