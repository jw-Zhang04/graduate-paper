"""Post-hoc review of saved scores. No imported archive code, new training or selection."""
from pathlib import Path
from zipfile import ZipFile
import io
import sys

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import log_softmax, softmax

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LOCAL = ROOT / "capacity_review_20261229"
CORE = ("CE", "LS10", "Prior", "SFixed", "Mass")
SCORES = ["F1", "acc", "top2", "NLL"]
KEY = ["ds", "h", "seed", "arch", "arm", "subject"]


def labels():
    d = pd.read_csv(ROOT / "selection/results/MOT/evaluation.csv.gz")
    folds = pd.read_csv(ROOT / "mechanism_20261222/projection/boundary/matched/folds.csv")
    d["fold"] = d.person.map(folds.query("ds=='MOT'").set_index("person").fold)
    ids = ((7,23,8,14,1), (6,22,27,21), (11,16,17,15), (19,25,26,5))
    lookup = {p: h for h, group in enumerate(ids) for p in group}
    with ZipFile(ROOT.parents[1]/"data/UCI-HAR.zip") as outer, \
            ZipFile(io.BytesIO(outer.read("UCI HAR Dataset.zip"))) as inner:
        folder = "UCI HAR Dataset/train/"
        people = np.loadtxt(inner.open(folder+"subject_train.txt"), dtype=int)
        with inner.open(folder+"y_train.txt") as y:
            rows = [(p, lookup[p], int(v)-1) for p, v in zip(people, y, strict=True) if p in lookup]
    assert len(d) == 10709 and len(rows) == 5902 and d.fold.notna().all()
    return {"MOT": d, "UCI": pd.DataFrame(rows, columns=["person","fold","y"])}


def cloud(folder):
    def arrays(archive, group):
        with np.load(io.BytesIO(archive.read("results/outputs_"+group+".npz"))) as bank:
            return dict(bank)
    with ZipFile(folder/"HAR_Transfer_09ee5c70_20261229.zip") as new, \
            ZipFile(folder/"HAR_Lightweight_1b954a13_20261228.zip") as old:
        bank = {}
        for group in ("MOT","UCI","orbit","matched"):
            data = arrays(new, group)
            assert not bank.keys() & data.keys()
            bank.update(data)
        assert len(bank) == 752
        refs = pd.concat([pd.read_csv(new.open(f+".csv")) for f in
                          ("results/subjects","results/match_subjects","results/orbit_subjects","reference/auxiliary")])
        refs["arm"] = refs.loss.replace({"T6D":"Prior", "T6W":"Mass"})
        rows, used = [], set()
        for ds, d in labels().items():
            prev = arrays(old, ds)
            for (h, seed, arch), t in refs[refs.ds==ds].groupby(["h","seed","arch"]):
                out = {}
                prefix = f"{ds}_{h}_{seed}_{arch}_"
                for arm, g in t.groupby("arm"):
                    # Unchanged matched targets reuse W, with the original prediction ID.
                    key = g.id.unique().item() if g.id.notna().all() else prefix+arm
                    if key in bank:
                        used.add(key)
                        out[arm] = bank[key]
                    else:
                        old_arm = "Mass" if key.endswith("_T6W") else arm
                        out[arm] = prev[prefix+old_arm]
                e = d[d.fold==h]
                rows.extend(score("cloud", ds, h, seed, arch, e.y.to_numpy(), e.person.to_numpy(), out))
        assert used == bank.keys()
        return pd.DataFrame(rows).set_index(KEY).sort_index(), refs.set_index(KEY)[SCORES].sort_index()


def temperature(z, target, w):
    # Minimize cross-entropy to labels or a soft reference in inverse temperature.
    expected = z[np.arange(len(z)), target] if target.ndim==1 else (z*target).sum(1)
    def gradient(inv):
        p = softmax(z*inv, axis=1)
        return np.sum(w*((p*z).sum(1)-expected))
    return 1/brentq(gradient, np.exp(-4), np.exp(4))


def probability(z, y, strata, anchor):
    lp = log_softmax(z, axis=1)
    p = np.exp(lp)
    nll = -lp[np.arange(len(y)),y]
    top = p.max(1)
    bins = np.minimum((top*10).astype(int),9)
    ece = np.abs(np.bincount(bins, weights=top-(p.argmax(1)==y))).sum()/len(y)
    brier = np.mean(((p-np.eye(z.shape[1])[y])**2).sum(1))
    result = dict(NLL=nll.mean(), ECE=ece, Brier=brier)
    if strata:
        result.update({k: (v*nll).mean() for k,v in strata.items()})
    # Repeat the split with CE's wrong choice fixed, even when other models disagree.
    if anchor is not None:
        choices = {"ce": (anchor!=y, anchor)}
        if strata:
            choices["wrong"] = (strata["wrong"], z.argmax(1))
        for name, (bad, rival) in choices.items():
            result.update(split_error(lp, nll, bad, rival, name))
    return result


def split_error(lp, nll, bad, rival, name):
    n = len(lp)
    other = lp[bad].copy()
    idx = np.arange(len(other)), rival[bad]
    prob = np.exp(other[idx])
    other[idx] = -np.inf
    rest = np.logaddexp.reduce(other,axis=1)
    assert np.allclose(prob + np.exp(rest), 1) and np.all(nll[bad]+rest >= -1e-12)
    return {name+"_mass": -rest.sum()/n, name+"_share": (nll[bad]+rest).sum()/n,
            name+"_top": prob.sum()/n, name+"_rate": bad.mean()}


def score(source, ds, h, seed, arch, y, people, out):
    strata = {}
    if "Prior" in out:
        preds = np.stack([out[k].argmax(1) for k in ("LS10","Prior","SFixed")])
        same = (preds==preds[0]).all(0)
        ok = preds[0]==y
        strata = dict(right=same & ok, wrong=same & ~ok, changed=~same)
    _, inv, counts = np.unique(people, return_inverse=True, return_counts=True)
    w = 1/counts[inv]
    ce = out["CE"].argmax(1)
    for arm, logits in out.items():
        z = logits.astype(float)
        assert len(z)==len(y) and np.isfinite(z).all()
        k = z.shape[1]
        for person in np.unique(people):
            test = people==person
            v, a = z[test], y[test]
            p = v.argmax(1)
            cm = np.bincount(k*a+p, minlength=k*k).reshape(k,k)
            f = 200*cm.diagonal()/(cm.sum(0)+cm.sum(1))
            top = np.argsort(-v, axis=1, kind="stable")[:,:2]
            masks = {name: m[test] for name,m in strata.items()} if arm in ("LS10","Prior","SFixed") else {}
            anchor = ce[test] if strata and (masks or arm=="T3D" or arm.startswith("rot")) else None
            row = dict(source=source, ds=ds, h=h, seed=seed, arch=arch, arm=arm, subject=person,
                       F1=f.mean(), acc=100*(p==a).mean(), top2=100*(top==a[:,None]).any(1).mean(),
                       **probability(v,a,masks,anchor))
            if arm in CORE or arm.startswith("rot") or arm in ("T3D","T3A","T6A","T3W"):
                t = temperature(z[~test],y[~test],w[~test])
                assert np.array_equal((v/t).argmax(1),p)
                row.update(T=t, **{"scaled_"+n:x for n,x in probability(v/t,a,masks,anchor).items()})
            if arm=="Prior":
                # Can a single rescaling mimic SFixed without seeing any labels?
                target = softmax(out["SFixed"][~test].astype(float),axis=1)
                t = temperature(z[~test],target,w[~test])
                loss = -log_softmax(v/t,axis=1)[np.arange(len(a)),a]
                row.update(mimic_T=t, mimic_NLL=loss.mean(),
                           **{"mimic_"+k:(loss*m).mean() for k,m in masks.items()})
            yield row


def local():
    for f in sorted((LOCAL/"predictions").glob("*.npz")):
        ds, h, seed = f.stem.split("_")
        with np.load(f) as data:
            for arch in ("small","base","wide"):
                out = {arm: data[arch+"_"+("Hard" if arm=="CE" else arm)] for arm in CORE}
                yield from score("local",ds,int(h),int(seed),arch,data["y"],data["person"],out)


def main(folder):
    c, ref = cloud(folder)
    assert c.index.is_unique and c.index.equals(ref.index)
    np.testing.assert_allclose(c[SCORES], ref, atol=1e-10, rtol=0)
    print("Cloud paired rows",len(c),"max error", (c[SCORES]-ref).abs().max().to_dict())
    l = pd.DataFrame(local()).set_index(KEY)
    assert l.index.is_unique and len(l)==3360
    check = l.groupby(["arch","arm","ds"])[["F1","NLL","top2"]].mean()
    raw = pd.read_csv(LOCAL/"levels.csv").query("ds!='All'").set_index(["width","arm","ds"])
    np.testing.assert_allclose(check,raw.sort_index()[check.columns],atol=6e-7,rtol=0)
    data = pd.concat([c,l]).reset_index()
    key = ["source","ds","arch","arm"]
    assert data.groupby(key+["subject"]).size().eq(2).all()
    measures = list(data.columns[data.columns.get_loc("F1"):])
    mean = data.groupby(key)[measures].mean()
    for pre in ("","scaled_"):
        part = mean.dropna(subset=[pre+"right"])
        np.testing.assert_allclose(part[[pre+x for x in ("right","wrong","changed")]].sum(1),part[pre+"NLL"])
        np.testing.assert_allclose(part[pre+"wrong_mass"]+part[pre+"wrong_share"],part[pre+"wrong"])
    prior = mean.xs("Prior",level="arm")
    np.testing.assert_allclose(prior[["mimic_right","mimic_wrong","mimic_changed"]].sum(1),prior.mimic_NLL)
    mean.to_csv(HERE/"scores.csv",float_format="%.8f")
    data.groupby(key+["seed"])[measures].mean().to_csv(HERE/"seeds.csv",float_format="%.8f")
    paired = data.set_index(["source", *KEY])
    for left, right in [("Prior","LS10"), ("SFixed","Prior")]:
        diff = paired.xs(left,level="arm")-paired.xs(right,level="arm")
        print(left,right,"scaled NLL, by fold, wide")
        print(diff.xs("wide", level="arch").scaled_NLL.groupby(["source","ds","h"]).mean().unstack().round(5))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path.home()/"Downloads")
