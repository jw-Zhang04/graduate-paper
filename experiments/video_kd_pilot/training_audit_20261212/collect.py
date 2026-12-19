"""Score each trained student separately and retain its paired out-of-fold margins."""
import argparse
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from sklearn.metrics import f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from source_audit import LOCAL, RESULTS, development
from partitions import GRID, split_indices
from regroup import OUT, read_corrected

KEY = ["stage","scheme","fold","seed","order","arm"]
METRICS = ["f1","auc","acc","nll","recall_0","recall_1","brier"]


def metrics(y, m):
    m = np.asarray(m, dtype="f8")
    assert m.ndim == 2 and len(y) == m.shape[1] and np.isfinite(m).all()
    pred = m > 0
    pos, neg = y==1, y==0
    p, n = int(pos.sum()), int(neg.sum())
    tp = pred[:,pos].sum(1)
    tn = (~pred[:,neg]).sum(1)
    wrong = n+p-tn-tp
    f1 = tp/(2*tp+wrong) + tn/(2*tn+wrong)
    ranks = rankdata(m, method="average", axis=1)
    auc = (ranks[:,pos].sum(1)-p*(p+1)/2)/(p*n)
    return dict(f1=f1, auc=auc, acc=(tp+tn)/(p+n), nll=np.logaddexp(0,m*(1-2*y)).mean(1),
                recall_0=tn/n, recall_1=tp/p, brier=np.mean((expit(m)-y)**2,axis=1))


def score_stage(stage, corrected, schemes=None, write=True):
    if stage in ("stress","loo_test"):
        from stress import read_design
        assert corrected
        root = OUT
        d, table = read_design()
    elif stage == "strong":
        from strong_only import read_strong
        assert corrected
        root = OUT
        d, table = read_strong()
    elif corrected:
        root = OUT
        d, table = read_corrected()
    else:
        root = RESULTS
        d = development()
        table = pd.read_csv(root/"partitions.csv")
    y = d.label.to_numpy()
    if schemes is None:
        registry = pd.read_csv(root/f"runs_{stage}.csv")
    else:
        files = sorted((LOCAL/"fits"/stage).glob("*/*/record.json"))
        registry = pd.DataFrame([json.loads(p.read_text(encoding="utf-8"))["config"]
                                 for p in files if p.parent.parent.name[0] in schemes])
        assert not write
    assert not registry.duplicated(KEY).any()
    rows = []
    prediction = []
    fold_maps = {}
    for task in registry.to_dict("records"):
        f, s = task["fold"],task["scheme"]
        key = {k:task[k] for k in KEY}
        folder = LOCAL/"fits"/stage/f"{s}{f}"/f"{task['arm']}_{task['seed']}_{task['order']}"
        if (s,f) not in fold_maps:
            fold_maps[s,f] = split_indices(d, table, s, f, inner=stage in ("inner","inner_loo"))
        tr,va = fold_maps[s,f]
        ty = y[tr]
        if stage=="random":
            ty = ty[np.random.default_rng(5121208+f).permutation(len(tr))]
        with np.load(folder/"outputs.npz") as z:
            np.testing.assert_array_equal(z["tr"],tr)
            np.testing.assert_array_equal(z["va"],va)
            assert z["loss"].shape[0] == max(GRID)
            obs = z["val"]
            stats = metrics(y[va],obs)
            if not rows:
                for j, m in enumerate(obs):
                    np.testing.assert_allclose(stats["f1"][j], f1_score(y[va],m>0,average="macro"), atol=1e-12, rtol=0)
                    np.testing.assert_allclose(stats["auc"][j], roc_auc_score(y[va],m), atol=1e-12, rtol=0)
            for prefix, target, field in (("train_",ty,"train"),("raw_",y[va],"raw"),("float_",y[va],"float_eval")):
                if field not in z:
                    continue
                margins = z[field]
                other = metrics(target,margins)
                stats.update({prefix+k:other[k] for k in ["f1","auc","acc","nll"]})
                if field != "train":
                    stats[prefix+"flips"] = np.sum((margins>0)!=(obs>0),axis=1)
            for j,e in enumerate(GRID):
                rows.append(dict(**key, epoch=e, n=len(va), n_train=len(tr),
                                 **{k:v[j] for k,v in stats.items()}))
            prediction.append(obs)
    scores = pd.DataFrame(rows)
    if write:
        scores.to_csv(root/f"scores_{stage}.csv.gz", index=False, float_format="%.12g")
        scores.groupby(["scheme","arm","epoch"])[METRICS+["train_f1","train_nll"]].mean().to_csv(
            root/f"means_{stage}.csv",float_format="%.10g")
        pack = {}
        for (s,f), (tr,va) in fold_maps.items():
            ids = np.flatnonzero((registry.scheme==s)&(registry.fold==f))
            vals = np.stack([prediction[k] for k in ids])
            prefix = f"{s}{f}_"
            pack[prefix+"rows"] = va
            pack[prefix+"runs"] = ids
            pack[prefix+"margins"] = vals.astype("f4") if np.array_equal(vals.astype("f4"),vals) else vals
        np.savez_compressed(root/f"predictions_{stage}.npz", epochs=GRID, **pack)
    return scores


def read_scores(root, stage):
    return pd.read_csv(root/f"scores_{stage}.csv.gz")


def predictions(root, stage):
    runs = pd.read_csv(root/f"runs_{stage}.csv")
    result = {}
    with np.load(root/f"predictions_{stage}.npz") as z:
        np.testing.assert_array_equal(z["epochs"],GRID)
        for s,f in runs.groupby(["scheme","fold"]).groups:
            tag = f"{s}{f}_"
            ids, va, vals = z[tag+"runs"], z[tag+"rows"], z[tag+"margins"]
            for ix,m in zip(ids,vals):
                r = runs.iloc[ix]
                assert r.scheme == s and r.fold == f
                result[s,f,r.seed,r["order"],r.arm] = (va,m.astype("f8",copy=False))
    assert len(result) == len(runs)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+")
    parser.add_argument("--corrected", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in args.stages:
            x = score_stage(name,args.corrected)
            print(name,len(x)//len(GRID),flush=True)
            print(x[x.epoch.isin([15,30])].groupby(["arm","epoch"])[["f1","auc","nll","train_f1","train_nll"]].mean().round(4))
