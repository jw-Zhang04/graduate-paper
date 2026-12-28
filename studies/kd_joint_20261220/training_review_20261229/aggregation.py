"""Audit person and pooled F1 on saved predictions. No model selection."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"assumption_review_20261228"))
from behavior import C, SEEDS, LABELS, manifest

CAP = ROOT/"capacity_review_20261229"


def f1(m):
    return (200*np.diagonal(m,axis1=-2,axis2=-1)/(m.sum(-1)+m.sum(-2))).mean(-1)


def outer():
    for ds,names in LABELS.items():
        k = len(names.split())
        plan = pd.read_csv(C/"locks"/f"{ds}_locked.csv").query("mode=='tuned'")
        for h,t in manifest(ds).groupby("h"):
            y = t.y.values
            idx = t.groupby("person").indices
            def pack(z):
                pred = z.argmax(1)
                return np.stack([np.bincount(k*y[i]+pred[i],minlength=k*k).reshape(k,k) for i in idx.values()])
            with np.load(C/"outer"/f"{ds}_{h}.npz") as bank:
                for s in SEEDS:
                    for a in plan[plan.h==h].itertuples():
                        yield "tuned",ds,s,"base",a.arm,pack(bank[f"fold{h}_{s}_{a.config}_{a.steps}"])
            for s in SEEDS[:2]:
                with np.load(CAP/"predictions"/f"{ds}_{h}_{s}.npz") as bank:
                    np.testing.assert_array_equal(y,bank["y"])
                    np.testing.assert_array_equal(t.person.values,bank["person"])
                    for tag in set(bank.files)-{"y","person"}:
                        w,a = tag.split("_")
                        yield "fixed600",ds,s,w,"CE" if a=="Hard" else a,pack(bank[tag])


def inner():
    for file in sorted((HERE/"inner/supplement").glob("*_cm.npz")):
        ds,ab,s,_ = file.stem.split("_")
        with np.load(file) as bank:
            val = ~np.isin(bank["folds"],list(map(int,ab)))
            for tag in bank.files:
                if tag.endswith("_p4"):
                    n,w,a,_ = tag.split("_")
                    yield "inner"+n,ds,int(s),{".5":"small","0.5":"small","1":"base","2":"wide"}[w],a,bank[tag][val]


def compare(records):
    cells = {}
    for mode,ds,s,w,a,m in records:
        cells.setdefault((mode,ds,w,a),{}).setdefault(s,[]).append(m)
    for key,seeds in cells.items():
        blocks = [np.concatenate(items) for items in seeds.values()]
        assert len(blocks)==(6 if key[0]=="tuned" else 2)
        matrix = np.stack(blocks)
        assert (matrix.sum(-1)>0).all()
        pooled = matrix.sum(1)
        yield (*key,f1(matrix).mean(),f1(pooled).mean(),f1(pooled.sum(0)))


if __name__=="__main__":
    cols = "mode ds width arm person pooled_per_seed pooled_all".split()
    out = pd.DataFrame([*compare(outer()),*compare(inner())],columns=cols)
    end = pd.read_csv(HERE/"supplement_end.csv")
    end["mode"] = "inner"+end.steps.astype(str)
    end["width"] = end.width.map({.5:"small",1:"base",2:"wide"})
    for ref,mode,col in [(end,"inner","val_F1"),(pd.read_csv(CAP/"levels.csv"),"fixed600","F1"),
                         (pd.read_csv(C/"results/levels.csv").query("mode=='tuned'"),"tuned","F1")]:
        keys = ["ds","arm"]+([] if mode=="tuned" else ["width"])+(["mode"] if mode=="inner" else [])
        if mode=="tuned":
            ref = ref[~ref.arm.str.endswith("64")]
            # The historical published ranking omitted LS10. Its predictions are still scored above.
            replay = ROOT/"assumption_review_20261228/cloud_replay/rescored_with_LS10.csv"
            if replay.exists():
                ref = pd.concat([ref,pd.read_csv(replay).query("arm=='LS10'")])
        m = out[out["mode"].str.startswith(mode)].merge(ref[ref.ds!="All"],on=keys,validate="1:1")
        assert len(m)==len(ref[ref.ds!="All"])
        np.testing.assert_allclose(m.person,m[col],rtol=0,atol=1e-6)
    out.sort_values(cols[:4]).to_csv(HERE/"aggregation.csv",index=False,float_format="%.6f")
    print(out[out.arm.isin(["Mass","Signal","KD","LS10","Prior","SFixed"])].groupby(["mode","width","arm"])[cols[4:]].mean().round(4))
