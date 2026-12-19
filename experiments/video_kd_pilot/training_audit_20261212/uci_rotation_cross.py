"""Cross stable original-window teacher targets with the same rotations as augmented CE."""
import numpy as np
import pandas as pd
import torch
from scipy.special import logsumexp
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from uci_check import LOCAL, OUT, read_split, split, fit, ConvHAR, predict
from uci_replication import rotation_input


def train():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x,y,people=read_split("train")
    frames,people_rows,checked=[],[],[]
    for design,key in (("A",1121212),("B",1121221)):
        base=LOCAL/("uci" if design=="A" else "uci_B")
        cache=LOCAL/f"uci_rotated_kd_{design}"
        groups=np.array_split(np.random.default_rng(key).permutation(np.unique(people)),5)
        for f,ids in enumerate(groups):
            tr,va,tx,vx,scaler=split(x,people,ids)
            path=base/f"{f}_teacher_20261120"
            states=torch.load(path/"states.pt",weights_only=True)
            model=ConvHAR(32)
            for e in (20,80):
                model.load_state_dict(states[e])
                with np.load(path/"predictions.npz") as old:
                    np.testing.assert_array_equal(old["people"],people[va])
                    np.testing.assert_array_equal(old[str(e)],predict(model,vx).numpy())
                q=predict(model,tx)
                assert q.shape==(len(tr),6) and not q.requires_grad
                method=f"rot{e}"
                for seed in range(12001,12004):
                    aug=rotation_input(x[tr],scaler,seed)
                    _,scores,subjects=fit(f,8,method,seed,tx,y[tr],vx,y[va],people[va],q,cache=cache,augment=aug)
                    frames.append(scores.assign(design=design))
                    people_rows.append(subjects.assign(design=design))
                    with np.load(cache/f"{f}_{method}_{seed}"/"predictions.npz") as z:
                        labels=z["y"]
                        np.testing.assert_array_equal(z["people"],people[va])
                        np.testing.assert_array_equal(labels,y[va].numpy())
                        for r in scores[scores.part=="val"].itertuples():
                            a=z[str(r.epoch)].astype(float)
                            loss=logsumexp(a,axis=-1)-a[np.arange(len(labels)),labels]
                            f1=f1_score(labels,a.argmax(1),average="macro")
                            checked.append(dict(design=design,fold=f,teacher_epoch=e,seed=seed,epoch=r.epoch,
                                nll_error=abs(r.nll-loss.mean()),f1_error=abs(r.f1-f1)))
    check=pd.DataFrame(checked)
    assert len(check)==300 and check.nll_error.max()<2e-6 and check.f1_error.max()<1.e-12
    check.to_csv(OUT/"rotation_cross_checks.csv",index=False)
    scores=pd.concat([*frames,pd.read_csv(OUT/"early_scores.csv"),
                      pd.read_csv(OUT/"replication_scores.csv").query("method=='rotate'")])
    subjects=pd.concat([*people_rows,pd.read_csv(OUT/"early_subjects.csv"),
                        pd.read_csv(OUT/"replication_subjects.csv").query("method=='rotate'")])
    for table in (scores,subjects):
        table["teacher_epoch"]=table.method.map(dict(rot20=20,rot80=80,kd20=20,kd=80)).astype("Int64")
        table["rotation"]=table.method.str.startswith("rot")
    cols=["design","seed","method","epoch"]
    assert len(scores)==2*5*3*6*5*2 and not scores.duplicated([*cols,"fold","part"]).any()
    assert len(subjects)==2*21*3*6*5 and not subjects.duplicated([*cols,"person"]).any()
    assert subjects.groupby(["design","person"]).fold.nunique().eq(1).all()
    scores.to_csv(OUT/"rotation_cross_scores.csv",index=False)
    subjects.to_csv(OUT/"rotation_cross_subjects.csv",index=False)


def summarize():
    scores=pd.read_csv(OUT/"rotation_cross_scores.csv")
    by_person=pd.read_csv(OUT/"rotation_cross_subjects.csv")
    means=scores.groupby(["design","epoch","part","method"])[["f1","nll","acc"]].mean()
    means.to_csv(OUT/"rotation_cross_means.csv")
    print(means.loc[(slice(None),[40,160],"val",slice(None)),:].round(5).to_string())
    # All seed, participant and window comparisons use exactly matched rotation draws.
    people=by_person.groupby(["design","epoch","person","method"])[["f1","nll"]].mean()
    weights=np.random.default_rng(7121220).multinomial(21,np.full(21,1./21),size=20000)/21
    intervals=[]
    for design,group in (("A",people.loc["A"]),("B",people.loc["B"]),
                         ("both",people.groupby(["epoch","person","method"]).mean())):
        for epoch in (40,160):
            for field in ("f1","nll"):
                values=group.loc[epoch][field].unstack("method")
                assert values.shape==(21,6) and not values.isna().any().any()
                diffs={f"{x}-{z}":values[x]-values[z] for x,z in (
                    ("rotate","ce"),("rot20","kd20"),("rot80","kd"),("rot20","rotate"),
                    ("rot80","rotate"),("rot20","rot80"),("kd20","ce"),("kd","ce"))}
                diffs["interaction20"]=diffs["rot20-rotate"]-diffs["kd20-ce"]
                diffs["interaction80"]=diffs["rot80-rotate"]-diffs["kd-ce"]
                for arm,x in diffs.items():
                    lo,hi=np.quantile(weights@x.to_numpy(),[.025,.975])
                    intervals.append(dict(design=design,epoch=epoch,metric=field,contrast=arm,
                        effect=x.mean(),positive=int((x>0).sum()),median=x.median(),low=lo,high=hi))
    result=pd.DataFrame(intervals)
    result.to_csv(OUT/"rotation_cross_intervals.csv",index=False)
    print(result.query("design=='both' and epoch==160").round(5).to_string(index=False))


if __name__=="__main__":
    train()
    with threadpool_limits(limits=1):
        summarize()
