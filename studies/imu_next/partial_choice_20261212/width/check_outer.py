"""Independent reconstruction of width test routes from public decisions and hard predictions."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
WIDTHS = (84, 168, 257)
METHODS = ("native", "common_g", "rms")
RULES = (*METHODS, "all_A", "all_B", "g_rms_A", "g_rms_B")
SEEDS = np.arange(2101,2141)
PANELS = {"known": (-1,), "held_person": (0,1,2,3,4)}


def read_panels():
    records = pd.read_csv(HERE.parent/"records.csv")
    dev = records[records.part=="dev"].reset_index(drop=True)
    old = records[records.part=="locked"].copy()
    fresh = pd.read_csv(HERE.parent/"transfer"/"tests.csv")
    use = fresh.person.isin(dev.person)
    np.testing.assert_array_equal(use, fresh.status!="new_person")
    new = fresh[use].copy()
    assert len(old)==512 and len(new)==412 and len(fresh)==419
    assert not set(old.record).intersection(dev.record)
    # Transfer and locked record numbers refer to different source tables.
    test = pd.concat([old.assign(batch="original"),new.assign(batch="additional")],ignore_index=True)
    assert not test.duplicated(["batch","record"]).any()
    assert pd.concat([dev,test]).groupby("person").fold.nunique().max()==1
    panels = {}
    for regime, keys in PANELS.items():
        assigned = set()
        for f in keys:
            train = dev[dev.fold!=f]
            with np.load(HERE/"predictions"/f"inner_{f}.npz") as z:
                np.testing.assert_array_equal(train.index,z["idx"])
                np.testing.assert_array_equal(train.record,z["record"])
                np.testing.assert_array_equal(z["seeds"],np.arange(101,141))
            with np.load(HERE/"predictions"/f"outer_{f}.npz") as z:
                part = test.iloc[z["idx"]]
                np.testing.assert_array_equal(part.record,z["record"])
                np.testing.assert_array_equal(z["widths"],WIDTHS)
                np.testing.assert_array_equal(z["methods"],METHODS)
                np.testing.assert_array_equal(z["seeds"],SEEDS)
                pred = z["pred"]
            assert pred.shape==(3,3,len(SEEDS),len(part),3) and 0<=pred.min()<=pred.max()<15
            targets = set(part.person)
            if regime=="held_person":
                assert part.fold.eq(f).all() and targets.isdisjoint(train.person)
                assert targets.isdisjoint(assigned)
            else:
                assert targets==set(train.person)
            assigned.update(targets)
            panels[f] = part, pred
        assert assigned==set(dev.person)
        covered = np.concatenate([panels[f][0].index.to_numpy() for f in keys])
        np.testing.assert_array_equal(np.sort(covered),test.index)
    return panels


def reconstruct(panels, choices, keys, batch, h, rule):
    selected, labels, predictions = [], [], []
    for f in keys:
        part,pred = panels[f]
        method = rule if rule in METHODS else choices.loc[(f,WIDTHS[h],rule),"method"]
        selected.append(method)
        use = part.batch==batch
        labels.extend(part.loc[use,"class_id"].to_list())
        predictions.append(pred[h,METHODS.index(method)][:,use.to_numpy(),:])
    assert len(labels)==(512 if batch=="original" else 412)
    y = np.tile(labels,3)
    # Pool by fold, then by window index, before a single sklearn score for each seed.
    data = np.concatenate(predictions,axis=1)
    points = np.array([100*f1_score(y,one.T.ravel(),average="macro",zero_division=0,labels=np.arange(15))
                       for one in data])
    return points, selected


def run():
    panels = read_panels()
    choices = pd.read_csv(HERE/"choices.csv").set_index(["panel","width","rule"],verify_integrity=True)
    index = ["regime","batch","width"]
    scores = pd.read_csv(HERE/"outer_scores.csv").set_index(index+["rule"],verify_integrity=True)
    seeds = pd.read_csv(HERE/"outer_seeds.csv").set_index(index+["rule","seed"],verify_integrity=True).sort_index()
    effects = pd.read_csv(HERE/"outer_effects.csv").set_index(index+["first","second"],verify_integrity=True)
    assert len(choices)==72 and len(scores)==84 and len(seeds)==3360
    rows = []
    for regime, keys in PANELS.items():
        for batch in ("original","additional"):
            target = pd.concat([panels[f][0] for f in keys])
            sample = target[target.batch==batch]
            for h,width in enumerate(WIDTHS):
                key = (regime,batch,width)
                base = dict(regime=regime,batch=batch,width=width,people=sample.person.nunique(),
                            records=len(sample),panels=" / ".join(map(str,keys)))
                estimates, methods = {}, {}
                for rule in RULES:
                    points, which = reconstruct(panels,choices,keys,batch,h,rule)
                    estimates[rule],methods[rule] = points,which
                    label = " / ".join(which)
                    ref = scores.loc[key+(rule,)]
                    ref_seed = seeds.loc[key+(rule,),"score"]
                    assert label==ref.choice and ref.people==base["people"] and ref.records==base["records"]
                    np.testing.assert_array_equal(ref_seed.index,SEEDS)
                    err = float(np.max(np.abs(points-ref_seed.to_numpy())))
                    assert err<1e-8 and abs(points.mean()-ref.score)<1e-8
                    rows.append(dict(**base,kind="fixed" if rule in METHODS else "selected",rule=rule,
                                     route=label,point=points.mean(),reference=ref.score,
                                     abs_error=abs(points.mean()-ref.score),seed_max_error=err))
                for family in ("all","g_rms"):
                    b,a = family+"_B",family+"_A"
                    delta = estimates[b]-estimates[a]
                    ref = effects.loc[key+(b,a)]
                    assert bool(ref.same_all_folds)==(methods[b]==methods[a])
                    assert abs(delta.mean()-ref.point)<1e-8
                    assert ref.positive_seeds==(delta>1e-9).sum() and ref.negative_seeds==(delta< -1e-9).sum()
                    rows.append(dict(**base,kind="contrast",rule=b+" - "+a,point=delta.mean(),
                                     reference=ref.point,abs_error=abs(delta.mean()-ref.point)))
    table = pd.DataFrame(rows)
    table.to_csv(HERE/"verification_outer_scores.csv",index=False,float_format="%.14g")
    print(table.groupby("kind").abs_error.agg(["size","max"]))
    print("Checked",len(seeds),"seed scores, max error",table.seed_max_error.max())
    print(table[table.rule=="all_B - all_A"][["regime","batch","width","point"]].to_string(index=False))


if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
