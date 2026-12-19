"""Independent, single-thread replay of selected offline-context fits and predictions."""
from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WIDTHS = (84, 168, 257)
METHODS = ("native", "common_g", "rms")
PANELS = (-1, 0)
equal = np.testing.assert_array_equal


def inputs(folder, part, public, source):
    """Join by split-local record index, keeping three distinct types of input."""
    pd.testing.assert_frame_equal(public, source[public.columns].reset_index(drop=True),
                                  check_dtype=False)
    sensor = "transfer/natural" if part == "transfer" else part
    with np.load(folder / f"{sensor}.npz") as raw, np.load(folder / "width" / f"{part}.npz") as blocks:
        equal(raw["record"], public.record)
        equal(blocks["record"], public.record)
        equal(blocks["lengths"], WIDTHS)
        motion, sound, latitude = raw["acc"], blocks["audio"], raw["latitude"]
        equal(raw["natural"], sound[0])
        equal(latitude, source.latitude.to_numpy(np.float32))
    assert motion.shape == (len(public), 3, 3, 66) and sound.shape == (3, len(public), 3, 52)
    equal(sound[2, :, 0], sound[2, :, 1])
    equal(sound[2, :, 1], sound[2, :, 2])
    return motion, sound, latitude


def matrix(data, rows, slots, width, unit):
    motion, sound, latitude = data
    x = np.column_stack((motion[rows, unit, slots], sound[width, rows, slots], latitude[rows]))
    assert x.shape == (len(rows), 119) and np.isfinite(x).all() and x.dtype == np.float32
    return x


def archive(stage, panel, table, idx):
    first = 101 if stage == "inner" else 2101
    with np.load(HERE / "predictions" / f"{stage}_{panel}.npz") as z:
        equal(z["methods"], METHODS)
        equal(z["widths"], WIDTHS)
        equal(z["seeds"], np.arange(first, first+40))
        equal(z["idx"], idx)
        equal(z["record"], table.iloc[idx].record)
        p, fits = z["pred"], z["training"]
    expected = ((3, 2, 3, 40, 2, len(idx), 2) if stage == "inner"
                else (3, 3, 40, len(idx), 3))
    assert p.shape == expected and 0 <= p.min() <= p.max() < 15 and np.isfinite(fits).all()
    return p, fits


def replay(x, y, test, target, train_f1, panel, h, u, seed, **fields):
    clf = ExtraTreesClassifier(n_estimators=128, criterion="entropy", max_features="sqrt",
                               min_samples_leaf=1, bootstrap=False, class_weight="balanced",
                               n_jobs=1, random_state=seed)
    clf.fit(x, y)
    score = 100*f1_score(y, clf.predict(x), average="macro", labels=np.arange(15), zero_division=0)
    actual = clf.predict(test)
    equal(actual, target)
    error = abs(score-train_f1)
    assert error < 1e-10
    return dict(panel=panel, width=WIDTHS[h], method=METHODS[u], seed=seed, **fields,
                train_windows=len(y), train_classes=len(np.unique(y)), test_windows=len(target),
                prediction_errors=int((actual != target).sum()), train_f1=score, train_f1_error=error)


def inner(dev, data):
    roles = pd.read_csv(ROOT / "roles.csv")
    pos = pd.Series(dev.index.to_numpy(), index=dev.record)
    assert pos.index.is_unique and len(roles) == 6*194
    for panel in PANELS:
        kept = dev.index[dev.fold != panel]
        local = pd.Series(np.arange(len(kept)), index=kept)
        excluded = set(dev.loc[dev.fold == panel, "person"])
        pred, fits = archive("inner", panel, dev, kept)
        for direction, turn in ((0, 0), (1, 2)):
            one = roles[(roles.direction == direction) & (roles["round"] == turn)]
            a, b, c = (pos.loc[one[k]].to_numpy() for k in "ABC")
            equal(np.sort(np.r_[a,b,c]), dev.index)
            group = dev.group.to_numpy()
            equal(group[a], group[b])
            equal(group[a], group[c])
            take = dev.fold.to_numpy()[c] != panel
            a, b, c = a[take], b[take], c[take]
            equal(np.sort(np.r_[a,b,c]), kept)
            rows = np.stack([a,c,c,c],axis=1).ravel()
            slots = np.tile([1,0,1,2], len(a))
            test_rows = np.repeat(np.r_[a,b], 2)
            test_slots = np.tile([0,2], 2*len(a))
            assert not set(zip(rows,slots)).intersection(zip(test_rows,test_slots))
            assert set(rows).isdisjoint(b) and set(rows).intersection(test_rows) == set(a)
            assert excluded.isdisjoint(dev.person.iloc[np.r_[rows,test_rows]])
            y = dev.class_id.to_numpy()[rows]
            for h,u,k in product((1,2), (0,1), (0,39)):
                x = matrix(data, rows, slots, h, u)
                t = matrix(data, test_rows, test_slots, h, u)
                p = pred[h,direction,u,k]
                target = np.r_[p[0,local.loc[a]].ravel(), p[1,local.loc[b]].ravel()]
                yield replay(x,y,t,target,fits[h,direction,turn,u,k],panel,h,u,101+k,
                             direction=direction, round=turn, groups=len(a),
                             held_people_in_fit=len(excluded.intersection(dev.person.iloc[rows])))


def outer(dev, data, folder, records, manifest):
    locked = records[records.part == "locked"].reset_index(drop=True)
    fresh = pd.read_csv(ROOT / "transfer" / "tests.csv")
    qc = pd.read_csv(folder / "transfer" / "qc.csv")
    old_source, new_source = manifest[manifest.part == "locked"], qc[qc.qc == "ok"]
    old = inputs(folder,"locked",locked,old_source)
    extra = inputs(folder,"transfer",fresh,new_source)
    # Separate record-number spaces. Check recording identity before joining predictions.
    assert not pd.concat([manifest,new_source]).duplicated(["uid","timestamp"]).any()
    use = fresh.person.isin(dev.person)
    equal(use, fresh.status != "new_person")
    table = pd.concat([locked, fresh[use]],ignore_index=True)
    assert len(locked) == 512 and use.sum() == 412
    assert pd.concat([dev,table]).groupby("person").fold.nunique().max() == 1
    for panel in PANELS:
        kept = dev.index[dev.fold != panel]
        train_rows = np.repeat(kept.to_numpy(),3)
        train_slots = np.tile(np.arange(3),len(kept))
        y = dev.class_id.to_numpy()[train_rows]
        idx = table.index[(table.fold == panel) | (panel < 0)]
        old_ix = locked.index[(locked.fold == panel) | (panel < 0)]
        new_ix = fresh.index[use & ((fresh.fold == panel) | (panel < 0))]
        equal(table.record.iloc[idx], np.r_[locked.record.iloc[old_ix],fresh.record.iloc[new_ix]])
        overlap = set(dev.person.iloc[kept]).intersection(table.person.iloc[idx])
        if panel >= 0:
            assert not overlap
        pred, fits = archive("outer", panel, table, idx)
        for h,u in product(range(3),range(3)):
            k = (0, 19, 39)[(h+u)%3]
            x = matrix(data,train_rows,train_slots,h,u)
            t = np.vstack([matrix(m,np.repeat(ids.to_numpy(),3),np.tile(np.arange(3),len(ids)),h,u)
                           for m,ids in ((old,old_ix),(extra,new_ix))])
            yield replay(x,y,t,pred[h,u,k].ravel(),fits[h,u,k],panel,h,u,2101+k,
                         old_records=len(old_ix),new_records=len(new_ix),common_people=len(overlap))


def run(cache, stage):
    folder = cache / ROOT.name
    records = pd.read_csv(ROOT / "records.csv")
    manifest = pd.read_csv(folder / "manifest.csv")
    dev = records[records.part == "dev"].reset_index(drop=True)
    assert len(dev) == 582 and dev.groupby("group").person.nunique().max() == 1
    assert dev.groupby("group").class_id.nunique().max() == 1
    assert dev.groupby("person").fold.nunique().max() == 1
    data = inputs(folder,"dev",dev,manifest[manifest.part == "dev"])
    rows = inner(dev,data) if stage=="inner" else outer(dev,data,folder,records,manifest)
    results = pd.DataFrame(list(rows))
    assert len(results) == (32 if stage=="inner" else 18)
    results.to_csv(HERE / f"verification_width_{stage}.csv", index=False, float_format="%.12g")
    print(stage, len(results), "fits,", results.test_windows.sum(), "predictions,",
          results.prediction_errors.sum(), "mismatches, maximum training F1 error", results.train_f1_error.max())


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("stage",choices=("inner","outer"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.cache,args.stage)
