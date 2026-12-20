"""Check actual float32 targets, stopping decisions, and predictions from raw windows."""
import numpy as np
import pandas as pd
from run import ARMS, BASE, OUT, ce, pools
import torch
from model import load, predict


def check_targets(d):
    with np.load(OUT/"targets.npz") as archive:
        for name in archive.files:
            if not name.startswith("E"):
                continue
            ids = name[1:]
            g = d[~d.fold.isin(list(map(int,ids)))]
            e,h,m = [archive[a+ids].astype(float) for a in ("E","H","D")]
            # Person first, action second: independent of the weight implementation in training.
            table = pd.DataFrame(e).groupby([g.person.to_numpy(),g.y.to_numpy()]).mean().groupby(level=1).mean()
            y = g.y.to_numpy()
            expected = table.to_numpy()[y]
            i = np.arange(len(y)),y
            np.testing.assert_allclose(m,expected,atol=1e-7,rtol=0)
            np.testing.assert_array_equal(e[i],h[i])
            expected[i] = 0
            expected *= ((1-e[i])/expected.sum(1))[:,None]
            expected[i] = e[i]
            np.testing.assert_allclose(h,expected,atol=1e-7,rtol=0)
    ledger = pd.read_csv(OUT/"teachers.csv",dtype={"excluded":str},keep_default_na=False)
    assert len(ledger)==28 and not ledger.duplicated(["excluded","scored_fold"]).any()
    for r in ledger.itertuples():
        held = [int(j) for j in r.excluded.split("-") if j]
        keep = ~d.fold.isin(held+[r.scored_fold])
        assert r.scored_fold not in held and sorted(d.person[keep].unique())==list(map(int,r.fit_people.split()))


def check_models(d,raw):
    val = pd.read_csv(OUT/"inner.csv.gz")
    stops = pd.read_csv(OUT/"stops.csv",index_col="fold")
    prior = pd.read_csv(BASE/"inner.csv.gz").query("pool=='dense'")
    keys = ["h","v","seed","step"]
    np.testing.assert_allclose(val.query("arm=='CE'").sort_values(keys)[["f1","nll"]],
                               prior.sort_values(keys)[["val_f1","val_nll"]],atol=1e-10,rtol=0)
    errors = []
    with np.load(OUT/"logits.npz") as saved:
        for h,rows in d[d.score].groupby("fold"):
            tr = d[d.fold!=h]
            for a in ARMS:
                vi = val[(val.h==h)&(val.arm==a)&(val.step*96>=len(d))]
                assert set(vi.v)==set(tr.fold) and set(vi.seed)==set(ce.INNER)
                assert vi.groupby("step").nll.mean().idxmin()==stops.at[h,a]
                for s in ce.SEEDS:
                    for t in {stops.at[h,a],stops.at[h,"CE"]}:
                        net,info = load(OUT/a/f"{t}_fold{h}_{s}.pt")
                        assert info["held"]==[h] and info["seed"]==s and info["step"]==t
                        assert info["people"]==sorted(tr.person.unique()) and info["n"]==len(tr)
                        z = saved[f"{h}_{s}_{a}_{t}"]
                        pred = predict(net,raw[rows.index]).numpy()
                        np.testing.assert_array_equal(pred.argmax(1),z.argmax(1))
                        np.testing.assert_allclose(pred,z,rtol=1e-5,atol=1e-4)
                        errors.append(abs(pred-z).max())
        assert len(errors)==len(saved.files)
    print("checked inner CE curves, targets, teachers and",len(errors),"checkpoints; max logit delta",max(errors))


if __name__=="__main__":
    torch.set_num_threads(1)
    d,raw = pools.build("MOT",verify=True)
    check_targets(d)
    check_models(d,raw)
