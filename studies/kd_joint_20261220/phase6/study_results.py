"""Score the decision rule separately from the exact, within-state candidate effects."""
from intervene import OUT, PREV, METHODS, FIRST, SEEDS
from score import scores, references, FIELDS, summarize
import numpy as np
import pandas as pd

KEY = ["dataset","teacher"]
MODEL = ["h","v","seed"]
INDEX = KEY+["role","person","seed"]
DIFFS = ("Hu-Hf","Gate-Shuffle","Gate-Hu","Gate-Hf","Shuffle-Hu","Gate-H")


def trace(path):
    raw = pd.read_csv(path/"steps.csv.gz")
    assert not raw.duplicated(MODEL+["arm","epoch","batch"]).any()
    ix = MODEL+["epoch","size"]
    plan = raw[raw.arm!="Hu"].pivot(index=ix+["batch"],columns="arm",values="use_hu")
    assert plan.notna().all().all()
    by_size = plan.groupby(level=ix).sum()
    np.testing.assert_array_equal(by_size.Gate,by_size.Shuffle)
    z = raw[(raw.v==-1)&(raw.arm!="Shuffle")].copy()
    z["current"] = z.ce_u-z.ce_f
    z["other"] = z.next_u-z.next_f
    worse = z.current>0
    assert (z.use_hu==((~worse)|(z.arm=="Hu"))).all()
    z["hurt"] = worse
    z["hurt_other"] = z.other>0
    z["both_improve"] = (z.ce_before>z.ce_f)&(z.ce_before>z.ce_u)
    z["raw_conflict"] = z.grad_dot<0
    z["raw_correct"] = z.raw_conflict==worse
    z["step_correct"] = (z.step_prediction>0)==worse
    z["logit_correct"] = (z.logit_dot<0)==worse
    z["same_sign"] = worse==z.hurt_other
    z["abs_current"] = z.current.abs()
    z["abs_other"] = z.other.abs()
    # Conditional expectation over all permutations at the same model state.
    z["choose"] = (~worse).astype(float)
    z["rate"] = z.groupby(ix+["arm"]).choose.transform("mean")
    z["local_adv"] = (z.choose-z.rate)*z.current
    z["other_adv"] = (z.choose-z.rate)*z.other
    z["block"] = (z.epoch-1)//10+1
    fields = ("current other hurt hurt_other both_improve raw_conflict raw_correct step_correct "
              "logit_correct same_sign abs_current abs_other choose local_adv other_adv "
              "grad_cos residual_ratio").split()
    assert np.isfinite(z[fields]).all().all()
    by_model = MODEL+["arm","block"]
    m = pd.concat([z,z.assign(block=0)]).groupby(by_model)[fields].mean()
    counts = z.groupby(MODEL+["arm"]).size()
    assert counts.groupby(["h"]).nunique().eq(1).all()
    assert m.local_adv.max()<1e-12
    return m.reset_index(),plan.reset_index()


def curves(path):
    fresh = pd.read_csv(path/"fit.csv.gz")
    outer = fresh[fresh.v==-1]
    inner = fresh[fresh.v>=0]
    old = PREV/"results"/path.parent.name/path.name
    prior = pd.read_csv(old/"fit.csv.gz")
    ix = ["h","seed","epoch"]
    for k in ["train_nll","train_f1"]:
        series = [a[a.arm=="Hu"].set_index(ix)[k].sort_index() for a in [outer,prior]]
        np.testing.assert_allclose(*series,rtol=0,atol=1e-12)
    all_train = pd.concat([outer,prior[prior.arm.isin(["H","Hf"])]])
    train = all_train.groupby(["arm","epoch"])[["train_nll","train_f1"]].mean().reset_index()
    valid = [inner]
    for directory in [old,PREV.parent/"phase4"/"results"/path.parent.name/path.name]:
        df = pd.read_csv(directory/"inner.csv.gz")
        valid.append(df.merge(inner[MODEL].drop_duplicates(),on=MODEL,validate="many_to_one"))
    val = pd.concat(valid,ignore_index=True)
    assert not val.duplicated(MODEL+["arm","epoch"]).any()
    assert val.groupby(MODEL+["epoch"]).size().eq(4).all()
    fields = ["train_nll","train_f1","val_nll","val_f1"]
    v = val.set_index(MODEL+["arm","epoch"])[fields]
    late = v.xs(30,level="epoch")-v.xs(20,level="epoch")
    late["reversal"] = (late.train_nll<0)&(late.val_nll>0)
    return train,late.reset_index()


def evaluation(ds,t,path):
    d = pd.read_csv(FIRST/"results"/ds/"index.csv")
    test,ref,profiles = references(ds,t,d)
    with np.load(path/"predictions.npz") as a:
        np.testing.assert_array_equal(a["arms"],METHODS[1:])
        np.testing.assert_array_equal(a["seeds"],SEEDS)
        z = np.stack([[a[f"z_{h}_{s}"] for s in SEEDS] for h in range(d.fold.nunique())])
    return pd.concat(scores(ds,t,"30",test,z,ref,profiles,arms=METHODS[1:]),ignore_index=True)


def paired(levels):
    means = levels.set_index(INDEX+["arm"],verify_integrity=True)[FIELDS].sort_index()
    diffs = {}
    for contrast in DIFFS:
        a,b = contrast.split("-")
        diffs[contrast] = means.xs(a,level="arm")-means.xs(b,level="arm")
    np.testing.assert_allclose(diffs["Gate-Hu"]-diffs["Shuffle-Hu"],diffs["Gate-Shuffle"],atol=1e-12)
    pairs = pd.concat(diffs,names=["contrast"]).reset_index()
    keys = KEY+["role","contrast"]
    summary = []
    for label,g in pairs.groupby(keys):
        row = summarize(g)
        row.update(up=int(g.groupby("person").F1.mean().gt(0).sum()),
                   seed_up=int(g.groupby("seed").F1.mean().gt(0).sum()))
        summary.append(dict(zip(keys,label))|row)
    pd.DataFrame(summary).to_csv(OUT/"summary.csv",index=False)
    pairs.to_csv(OUT/"pairs.csv.gz",index=False)
    pairs.groupby(["dataset","role","contrast","person"])[FIELDS].mean().to_csv(OUT/"people.csv")
    pairs.groupby(keys+["seed"])[FIELDS].mean().to_csv(OUT/"seeds.csv")
    levels.groupby(KEY+["arm","role"])[FIELDS].mean().to_csv(OUT/"absolute.csv")


def main():
    models,train,late,choices = [],[],[],[]
    prior = pd.read_csv(PREV/"results"/"levels.csv.gz",dtype={"endpoint":str})
    values = [prior[(prior.endpoint=="30")&prior.arm.isin(["Hf","Hu","H"])]]
    for ds in ("USC","MOT"):
        for t in ("tree","deep"):
            path = OUT/ds/t
            m,plan = trace(path)
            a,b = curves(path)
            for results,frame in [(models,m),(train,a),(late,b),(choices,plan)]:
                results.append(frame.assign(dataset=ds,teacher=t))
            values.append(evaluation(ds,t,path))
    model = pd.concat(models,ignore_index=True)
    model.to_csv(OUT/"model_steps.csv",index=False)
    model.groupby(KEY+["arm","block"]).mean(numeric_only=True).drop(columns=MODEL).to_csv(OUT/"local.csv")
    pd.concat(train).to_csv(OUT/"train.csv",index=False)
    pd.concat(late).to_csv(OUT/"late.csv",index=False)
    counts = pd.concat(choices).assign(changed=lambda d:d.Gate!=d.Shuffle)
    counts.groupby(KEY+["v"]).agg(steps=("size","size"),hu=("Gate","sum"),swapped=("changed","sum")).to_csv(OUT/"counts.csv")
    levels = pd.concat(values,ignore_index=True)
    assert len(levels)==38*2*6*2*5 and np.isfinite(levels[FIELDS]).all().all()
    levels.to_csv(OUT/"levels.csv.gz",index=False)
    paired(levels)
    summary = pd.read_csv(OUT/"summary.csv")
    print(summary.loc[summary.role=="unseen",KEY+["contrast","F1","F1_lo","F1_hi","up","seed_up","NLL","match"]].round(5).to_string(index=False))


if __name__=="__main__":
    main()
