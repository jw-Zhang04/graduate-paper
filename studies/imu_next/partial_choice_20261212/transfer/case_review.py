"""Post hoc checks for five participants. No rows or outcomes are excluded."""
import argparse
import ast
import json
from pathlib import Path
from zipfile import ZipFile

from verify import HERE, SEEDS, donor_replay, model, read_inputs, windows
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

CASES = (50, 35, 6, 30, 34)
MAG = "raw_acc:magnitude_stats:mean"
MFCC = "audio_naive:mfcc0:mean"


def metadata(root):
    main = pd.read_csv(root / "manifest.csv")
    test = pd.read_csv(root / "transfer" / "qc.csv").query("qc=='ok'").reset_index(drop=True)
    assert len(main) == 1094 and len(test) == 419
    for data, path in [(main, HERE.parent / "records.csv"), (test, HERE / "tests.csv")]:
        public = pd.read_csv(path)
        pd.testing.assert_frame_equal(data[public.columns], public, check_dtype=False)
    test["part"] = "transfer"
    return main, test


def signal(root, row, kind):
    folder = root / "transfer" if row["part"] == "transfer" else root
    return folder / "raw" / f"{row['person']:02}_{int(row['timestamp'])}_{kind}.dat"


def magnitudes(root, main, test):
    # Same original time support as the inputs, before interpolation and downsampling.
    rows = []
    for rec in pd.concat([main, test], ignore_index=True).to_dict("records"):
        raw = np.loadtxt(signal(root, rec, "acc"))
        assert raw.shape[1] == 4 and len(raw) >= 600 and np.isfinite(raw).all()
        sec = raw[:, 0] - raw[0, 0]
        assert sec[-1] >= 12 and (np.diff(sec) > 0).all()
        mag = np.linalg.norm(raw[:, 1:], axis=1) / (9.80665 if rec["platform"] == "android" else 1)
        assert np.isclose(mag.mean(), rec[MAG], rtol=1e-4, atol=1e-4)
        result = dict(part=rec["part"], record=rec["record"], person=rec["person"],
                      mean_12s=mag[sec < 12].mean(), mean_full=mag.mean())
        for j in range(3):
            use = (sec >= 4*j) & (sec < 4*j + 4)
            assert use.sum() >= 2 and np.diff(np.r_[4*j, sec[use], 4*j+4]).max() <= .15
            result[f"mean_w{j}"] = mag[use].mean()
        rows.append(result)
    data = pd.DataFrame(rows)
    assert not data.duplicated(["part", "record"]).any()
    for col in ["12s", "full", "w0", "w1", "w2"]:
        key = "mean_" + col
        data["rank_part_" + col] = data.groupby("part")[key].rank(method="min").astype(int)
        data["rank_all_" + col] = data[key].rank(method="min").astype(int)
        data["rank_self_" + col] = data.groupby(["part", "person"])[key].rank(method="min").astype(int)
    data.drop(columns="person").to_csv(HERE / "case_magnitude.csv", index=False, float_format="%.12g")
    print("Magnitude checks by split", data.part.value_counts().to_dict(), flush=True)
    return data


def source_check(cache, main, test, x, q):
    """Re-read original annotation rows and rebuild runs before filtering any labels."""
    root = cache / HERE.parent.name
    def names(archive):
        return {s.rsplit("/", 1)[-1].split(".")[0]: s for s in archive.namelist() if s.endswith("csv.gz")}
    notebook = cache / "02-label_mapping_multiclass_extrasensory.ipynb"
    text = "".join(json.loads(notebook.read_text(encoding="utf8"))["cells"][0]["source"])
    mapping, = [ast.literal_eval(n.value) for n in ast.parse(text).body if isinstance(n, ast.Assign)]
    ids = dict(zip(main.label, main.class_id))
    prior = pd.concat([pd.read_csv(p, usecols=["uid", "timestamp"]) for p in
                       (cache / "attoumi_sample.csv", root / "candidates.csv", root / "prospective" / "members.csv")])
    first = pd.read_csv(cache / "selected.csv")
    dev = main.query("part=='dev'").reset_index(drop=True)
    fresh = pd.read_csv(root / "transfer" / "candidates.csv")
    positive = sorted({term for terms in mapping for term in terms} | {"STANDING_AND_MOVING", "EXERCISING"})
    audit = {}
    with ZipFile(cache / "original_labels.zip") as a, ZipFile(cache / "features.zip") as b:
        labs, signals = names(a), names(b)
        for p in CASES:
            uid = sorted(signals)[p-1]
            raw = pd.read_csv(a.open(labs[uid]), compression="gzip").sort_values("timestamp")
            raw.columns = raw.columns.str.removeprefix("original_label:")
            assert raw.timestamp.is_unique
            mapped, prev, last, bout = {}, None, 0, 0
            for ts, bits in zip(raw.timestamp, raw[positive].eq(1).to_numpy()):
                yes = {k for k, flag in zip(positive, bits) if flag}
                hits = [ids[name] for required, name in mapping.items() if yes.issuperset(required)]
                current = hits[-1] if hits else None
                if current is None or prev != current or ts-last > 90:
                    bout += 1
                mapped[ts] = (hits, bout, "|".join(sorted(yes)))
                prev, last = current, ts
            published = pd.read_csv(b.open(signals[uid]), compression="gzip", usecols=["timestamp", MAG, MFCC])
            pilot = first.loc[first.person_order == p, "feature_row"]
            blocked = np.r_[published.loc[pilot, "timestamp"], prior.loc[prior.uid == uid, "timestamp"]]
            published = published.set_index("timestamp")
            person_main = main[main.person == p]
            previous = {mapped[s][1] for s in person_main.timestamp}
            train_t = dev.loc[dev.person == p, "timestamp"].to_numpy()
            all_new = fresh.loc[fresh.person == p, "timestamp"].to_numpy()
            assert np.diff(np.sort(all_new)).min() >= 600
            assert len(set(mapped[t][1] for t in all_new)) == len(all_new)
            assert previous.isdisjoint(mapped[t][1] for t in all_new)
            for data, feats in ((dev, x), (test, q)):
                for i, record in data[data.person == p].iterrows():
                    ts = record.timestamp
                    hits, number, active = mapped[ts]
                    assert record.uid == uid and hits[-1] == record.class_id == ids[record.label]
                    assert record.multi_rule == (len(hits) > 1) and number == record.bout
                    np.testing.assert_allclose(published.loc[ts, [MAG, MFCC]], record[[MAG, MFCC]].to_numpy(float))
                    frames = pd.read_csv(signal(root, record, "audio"), header=None).dropna(axis=1, how="all").to_numpy()
                    assert frames.shape[0] >= 257 and frames.shape[1] == 13 and np.isfinite(frames).all()
                    assert np.isclose(frames[:, 0].mean(), record[MFCC], rtol=1e-4, atol=1e-4)
                    for j, offset in enumerate((0, 87, 173)):
                        w = frames[offset:offset+84]
                        summary = np.r_[w.mean(0), w.std(0), w.min(0), w.max(0)].astype(np.float32)
                        np.testing.assert_array_equal(summary, feats["common_g"][3*i+j, 66:-1])
                    if data is test:
                        assert record.gap_prior == abs(blocked-ts).min() >= 600
                        assert record.gap_dev == abs(train_t-ts).min() >= 3600
                        assert record.later_all == (ts > train_t.max())
                        audit[i] = (active, hits)
    assert len(audit) == 48
    return audit


def counts(vector):
    ids, n = np.unique(vector, return_counts=True)
    return "|".join(f"{c}={k}" for c, k in zip(ids, n))


def review(cache, main, test):
    dev, targets, train_x, test_x, times = read_inputs(cache)
    tags = source_check(cache, main, test, train_x, test_x)
    donors = donor_replay(dev, times)
    reference = pd.read_csv(HERE / "matched_people.csv").query("method=='common_g'").set_index(["person", "subset"])
    y = dev.class_id.to_numpy()
    rows = []
    fits = checks = 0
    for p in CASES:
        target = targets[targets.person == p]
        known = set(y[dev.person == p])
        base = dev.index[dev.person != p].to_numpy()
        plans = np.array([[donors[p, seed].get(i, i) for i in base] for seed in SEEDS])
        assert (y[base] == y[plans]).all()
        with np.load(HERE / "history" / f"person_{p:02}.npz") as a:
            for key, correct in [("seeds", SEEDS), ("record", target.record), ("branches", ["common_g", "native"]),
                                 ("without", base), ("with_person", plans)]:
                np.testing.assert_array_equal(a[key], correct)
            pred = a["pred"][:, 0]
            prior, truth = a["history_probability"][:, 0], a["truth_probability"][:, 0]
        assert pred.shape == (40, 2, len(target), 3)
        if p in (50, 35):
            query = test_x["common_g"][windows(target.index)]
            actual = np.repeat(target.class_id.to_numpy(), 3)
            for k in (0, len(SEEDS)-1):
                for h, subset in enumerate((base, plans[k])):
                    idx = windows(subset)
                    fit = model(SEEDS[k]).fit(train_x["common_g"][idx], y[idx//3])
                    found = fit.predict(query)
                    probability = fit.predict_proba(query)
                    np.testing.assert_array_equal(found, pred[k, h].ravel())
                    for m, saved in [(probability[:, sorted(known)].sum(axis=1), prior),
                                     (probability[np.arange(len(actual)), actual], truth)]:
                        np.testing.assert_allclose(m*100, saved[k, h].ravel(), rtol=0, atol=1e-5)
                    fits += 1
                    checks += len(query)
        for status in ("seen", "new_pair"):
            mask = target.status.to_numpy() == status
            ref = reference.loc[p, status]
            assert ref.records == mask.sum()
            for h, condition in enumerate(("without", "with")):
                labels = target.loc[mask, "class_id"].to_numpy()
                subset = pred[:,h,mask,:]
                for metric, value in [("accuracy", 100*(subset==labels[:,None]).mean()),
                                      ("prior_choice", 100*np.isin(subset, list(known)).mean()),
                                      ("prior_probability", prior[:,h,mask,:].mean(dtype=np.float64)),
                                      ("true_probability", truth[:,h,mask,:].mean(dtype=np.float64))]:
                    assert abs(value-ref[metric+"_"+condition]) < 1e-7
        for j, (i, r) in enumerate(target.iterrows()):
            active, matches = tags[i]
            without, with_person = pred[:,0,j].ravel(), pred[:,1,j].ravel()
            correct0, correct1 = without == r.class_id, with_person == r.class_id
            lost, gained = correct0 & ~correct1, ~correct0 & correct1
            assert len(correct0) == 120
            rows.append(dict(record=r.record, status=r.status, class_id=r.class_id,
                             positive_tags=active, matched_classes="|".join(map(str, matches)),
                             later_all=r.later_all, window_seed_pairs=len(correct0),
                             correct_without=correct0.sum(), correct_with=correct1.sum(),
                             lost=lost.sum(), gained=gained.sum(),
                             lost_to_prior=np.isin(with_person[lost], list(known)).sum(),
                             lost_to_other_true_rule=np.isin(with_person[lost], matches).sum(),
                             lost_to=counts(with_person[lost]), gained_from=counts(without[gained]),
                             predictions_without=counts(without), predictions_with=counts(with_person)))
    assert fits == 8 and checks == 96 and len(rows) == 48
    print("Checked 57 development and 48 test recordings,", fits, "fits,", checks, "refitted windows. No discrepancies.")
    return pd.DataFrame(rows).sort_values("record")


def save_cases(rows):
    # Use the existing crossed-source predictions as a descriptive check. No further fits.
    tagged = []
    for p in CASES:
        f = f"person_{p:02}.npz"
        with np.load(HERE / "history" / f) as original, np.load(HERE / "hybrid" / f) as crossed:
            for key in ["seeds", "branches", "record", "without", "with_person"]:
                np.testing.assert_array_equal(original[key], crossed[key])
            np.testing.assert_array_equal(crossed["cells"], ["01","10"])
            y = rows.set_index("record").loc[crossed["record"], "class_id"].to_numpy()
            score = (crossed["pred"][:,0] == y[:,None]).sum(axis=(0,3))
            tagged.append(pd.DataFrame(dict(record=crossed["record"], correct_01=score[0], correct_10=score[1])))
    table = rows.merge(pd.concat(tagged), on="record", validate="1:1")
    assert len(table) == 48 and (table.window_seed_pairs == 120).all()
    table.to_csv(HERE / "case_records.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    cache = parser.parse_args().cache
    with threadpool_limits(limits=1):
        root = cache / HERE.parent.name
        main, test = metadata(root)
        magnitudes(root, main, test)
        save_cases(review(cache, main, test))
