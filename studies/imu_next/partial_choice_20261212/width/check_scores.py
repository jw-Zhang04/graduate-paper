"""Reconstruct all width decisions from record-level prediction pairs, without training."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
METHODS = ("native", "common_g", "rms")
PREFERENCE = ("common_g", "rms", "native")
WIDTHS = (84, 168, 257)
LABELS = np.arange(15)


def check_score(truth, prediction, sklearn_check):
    # Keep the two endpoint columns separate so no flattening order is assumed.
    cm = np.zeros((15,15), dtype=np.int64)
    for slot in (0,1):
        np.add.at(cm, (truth, prediction[:,slot]), 1)
    assert cm.sum() == 2*len(truth)
    support = cm.sum(axis=0) + cm.sum(axis=1)
    per_class = np.divide(2*cm.diagonal(), support, out=np.zeros(15), where=support>0)
    score = 100*per_class.mean()
    if sklearn_check:
        reference = 100*f1_score(np.r_[truth,truth], np.r_[prediction[:,0],prediction[:,1]],
                                 labels=LABELS, average="macro", zero_division=0)
        assert abs(reference-score) < 1e-10
        return score, abs(reference-score)
    return score, 0.


def measurements(dev, panel):
    take = dev[dev.fold != panel]
    with np.load(HERE/"predictions"/f"inner_{panel}.npz") as z:
        np.testing.assert_array_equal(z["record"], take.record)
        np.testing.assert_array_equal(z["idx"], take.index)
        np.testing.assert_array_equal(z["seeds"], np.arange(101,141))
        np.testing.assert_array_equal(z["methods"], METHODS)
        np.testing.assert_array_equal(z["widths"], WIDTHS)
        pred = z["pred"]
    assert pred.shape == (3,2,3,40,2,len(take),2)
    assert 0 <= pred.min() <= pred.max() < 15
    truth = take.class_id.to_numpy()
    scores = {}
    max_error = {}
    for h,width in enumerate(WIDTHS):
        for v,view in enumerate("AB"):
            for u,method in enumerate(METHODS):
                per_seed = np.empty((40,2))
                checks = []
                for k,d in np.ndindex(40,2):
                    p = pred[h,d,u,k,v]
                    per_seed[k,d],err = check_score(truth,p,k in (0,39))
                    checks.append(err)
                scores[width,view,method] = per_seed.mean(axis=1)
                max_error[width,view,method] = max(checks)
    return scores,max_error


def verify():
    records = pd.read_csv(HERE.parent/"records.csv")
    dev = records[records.part=="dev"].reset_index(drop=True)
    choices = pd.read_csv(HERE/"choices.csv").set_index(["panel","width","rule"], verify_integrity=True)
    effects = pd.read_csv(HERE/"effects.csv").set_index(["panel","width","metric"], verify_integrity=True)
    assert len(choices)==72 and len(effects)==36
    rows = []
    for panel in range(-1,5):
        scores,errors = measurements(dev, panel)
        gaps = {}
        for width in WIDTHS:
            for view in "AB":
                avg = {m:scores[width,view,m].mean() for m in METHODS}
                gap = scores[width,view,"native"]-scores[width,view,"common_g"]
                gaps[width,view] = gap
                for family,order in (("all",PREFERENCE),("g_rms",PREFERENCE[:2])):
                    rule = family+"_"+view
                    original = choices.loc[panel,width,rule]
                    winner = max(order,key=lambda m:round(avg[m],10))
                    discrepancy = max(abs(avg[m]-original[m]) for m in METHODS)
                    assert winner==original.method and discrepancy<1e-8
                    assert abs(gap.mean()-original.gap)<1e-8
                    assert abs(avg[winner]-original.score)<1e-8
                    rows.append(dict(kind="choice", panel=panel, width=width, rule=rule,
                                     method=winner, method_match=int(winner==original.method),
                                     **avg, gap=gap.mean(), score=avg[winner], max_method_error=discrepancy,
                                     sklearn_max_error=max(errors[width,view,m] for m in METHODS),
                                     reference=original.score,absolute_error=abs(avg[winner]-original.score)))
        for width in WIDTHS[1:]:
            delta = {v:gaps[width,v]-gaps[84,v] for v in "AB"}
            delta["excess"] = delta["A"] - delta["B"]
            for metric,x in delta.items():
                original = effects.loc[panel,width,metric]
                np.testing.assert_allclose([x.mean(),x[:20].mean(),x[20:].mean()],
                    [original.point,original.first20,original.last20],rtol=0,atol=1e-8)
                pos,neg = int((x>1e-9).sum()),int((x< -1e-9).sum())
                assert (pos,neg)==(original.positive_seeds,original.negative_seeds)
                rows.append(dict(kind="effect",panel=panel,width=width,rule=metric,score=x.mean(),
                                 first20=x[:20].mean(),last20=x[20:].mean(),positive_seeds=pos,
                                 negative_seeds=neg,reference=original.point,
                                 absolute_error=abs(x.mean()-original.point)))
    table = pd.DataFrame(rows)
    table.to_csv(HERE/"verification_scores.csv",index=False,float_format="%.14g")
    print("Matching decisions",int(table.method_match.sum()),"of",len(choices),
          "max method error",table.max_method_error.max(),"max sklearn error",table.sklearn_max_error.max())
    print("Verified effects",len(effects),"max error",table[table.kind=="effect"].absolute_error.max())
    print(table[(table.panel==-1)&(table.rule=="excess")][["width","score","reference","absolute_error"]]
          .to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        verify()
