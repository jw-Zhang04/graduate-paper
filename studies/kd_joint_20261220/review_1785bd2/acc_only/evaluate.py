"""Evaluate frozen WISDM students, then audit overlap against the original paired streams."""
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch

from wisdm_accel import ACT, DEST, HERE, SEC, SOURCE, build, stream
import wisdm
from train_width import ce, load

ARMS = ("CE", "H50", "E50")
KEY = ["fold", "person", "seed", "arm"]
METRICS = ["F1", "acc", "NLL"]


@torch.inference_mode()
def infer(d, raw):
    old = pd.read_csv(DEST/"index.csv.gz")
    x = ce.worker_args(d.assign(**{"eval": False}), raw, {})[0]
    rows, predictions = [], {}
    for h, step in pd.read_csv(DEST/"steps.csv")[["fold", "common"]].itertuples(index=False):
        fit = old[old.fold != h]
        test = d[d.fold == h]
        assert set(test.person) == set(old.loc[old.fold == h, "person"])
        assert set(fit.person).isdisjoint(test.person)
        batch = torch.from_numpy(x[test.index])
        groups = test.reset_index(drop=True).groupby("person")
        for seed in ce.SEEDS:
            for arm in ARMS:
                net, meta = load(DEST/f"fold{h}_{seed}"/f"base_{arm}_{step}.pt")
                assert (meta["ds"], meta["held"], meta["seed"], meta["condition"], meta["step"],
                        meta["width"], meta["n"]) == ("WISDM", [h], seed, arm, step, 1, len(fit))
                assert set(meta["people"]) == set(fit.person)
                z = torch.cat([net(t) for t in batch.split(512)]).numpy()
                assert np.isfinite(z).all()
                pred = z.argmax(1)
                predictions[h, seed, arm] = pred
                for p, group in groups:
                    i, y = group.index, group.y.to_numpy()
                    f1, nll = ce.train.by_person(z[i], y, group.person.to_numpy())
                    rows.append((h, p, seed, arm, len(y), f1, 100*(pred[i] == y).mean(), nll))
    scores = pd.DataFrame(rows, columns=KEY+["n"]+METRICS)
    ref = pd.read_csv(DEST/"scores.csv.gz")
    ref = ref.query("view=='external' and stop=='common' and width=='base' and arm in @ARMS")
    result = scores.merge(ref[KEY+["n"]+METRICS], on=KEY, suffixes=("", "_old"), validate="1:1")
    assert len(result) == len(ref) == len(scores) == 48*6*3
    return result, predictions


def audit(d, raw, info, predictions):
    # Only this retrospective comparison reads gyroscope files. Old indices lack timestamps.
    old, six, original = wisdm.build()
    pd.testing.assert_frame_equal(old, pd.read_csv(DEST/"index.csv.gz"))
    pd.testing.assert_frame_equal(original, pd.read_csv(DEST/"recordings.csv"))
    both = np.concatenate([raw, six[:, :, :3]])
    _, group = np.unique(both.reshape(len(both), -1), axis=0, return_inverse=True)
    assert pd.concat([d.person, old.person]).groupby(group).nunique().max() == 1
    fields = ["person", "act", "eligible", "possible", "valid"]
    coverage = info.merge(original[fields], on=fields[:2], suffixes=("", "_old"), validate="1:1")
    starts = {}
    with ZipFile(SOURCE) as z:
        for p, group in coverage[coverage.eligible_old].groupby("person"):
            gyro = stream(z, p, "gyro")
            for row in group.itertuples():
                starts[p, row.act] = max(row.first_ns, gyro[row.act].time.iloc[0])
    origins = pd.Series(starts, name="old_first_ns", dtype="Int64")
    coverage = coverage.join(origins, on=["person", "act"])
    old["start_ns"] = [starts[p, ACT[y]]+2*SEC*i for p, y, i in
                       old[["person", "y", "window"]].itertuples(index=False)]
    same = d.reset_index().merge(old.reset_index(), on=["person", "y", "fold", "start_ns"],
                                 suffixes=("", "_old"), validate="1:1")
    np.testing.assert_array_equal(raw[same["index"]], six[same.index_old, :, :3])
    counts = same.assign(act=same.y.map(dict(enumerate(ACT)))).groupby(["person", "act"]).size()
    coverage = coverage.join(counts.rename("same"), on=["person", "act"])
    coverage["same"] = coverage.same.fillna(0).astype(int)
    assert coverage.same.sum() == len(same) and len(coverage) == 51*5
    pos, prev = d.groupby("fold").cumcount(), old.groupby("fold").cumcount()
    checks = []
    for (h, seed, arm), pred in predictions.items():
        matched = same[same.fold == h]
        with np.load(DEST/f"fold{h}_{seed}/predictions.npz") as saved:
            before = saved["common_base_"+arm][prev[matched.index_old]]
        after = pred[pos[matched["index"]]]
        np.testing.assert_array_equal(after, before)
        checks.append((h, seed, arm, len(after), (after != before).sum()))
    return coverage, pd.DataFrame(checks, columns="fold seed arm same different".split())


def compare(scores):
    rng = np.random.default_rng(71301221)
    seeds = rng.multinomial(6, np.full(6, 1/6), size=25000)/6
    people = rng.multinomial(48, np.full(48, 1/48), size=25000)/48
    rows = []
    for metric in METRICS:
        f = scores.set_index(KEY)[[metric, metric+"_old"]].unstack("arm").sort_index()
        for label in (*ARMS, "H50-CE", "E50-CE", "E50-H50"):
            arms = label.split("-")
            values = f.xs(arms[0], axis=1, level="arm")
            if len(arms) == 2:
                values = values-f.xs(arms[1], axis=1, level="arm")
            new, old = (values[col].to_numpy().reshape(48, 6) for col in (metric, metric+"_old"))
            for view, arr in [("old", old), ("accel", new), ("accel-old", new-old)]:
                dist = (people@arr*seeds).sum(1)
                rows.append((metric, label, view, arr.mean(), *np.percentile(dist, [2.5, 97.5])))
    return pd.DataFrame(rows, columns="metric contrast view mean low high".split())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    d, raw, info = build()
    scores, predictions = infer(d, raw)
    paired = compare(scores)
    print(paired[paired.metric == "F1"].round(5).to_string(index=False), flush=True)
    coverage, checks = audit(d, raw, info, predictions)
    print(coverage[["valid", "valid_old", "same"]].sum(), checks[["same", "different"]].sum())
    d.to_csv(HERE/"index.csv.gz", index=False)
    scores.to_csv(HERE/"scores.csv.gz", index=False)
    coverage.to_csv(HERE/"coverage.csv", index=False)
    checks.to_csv(HERE/"checks.csv", index=False)
    paired.to_csv(HERE/"paired.csv", index=False, float_format="%.9f")
