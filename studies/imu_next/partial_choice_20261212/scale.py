"""Hold iPhone targets bit-identical while reallocating the scale change among other people."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import fit
from design import HERE, PRIVATE, SEEDS, VIEWS, meta, layout, save
from probability import OUT

sys.path.insert(0, str(HERE.parent))
from fixed_train_audio_20261202.experiment import window_values
from classifier.extract import G, feature_function


def assignments(dev):
    people = dev.drop_duplicates("group").groupby(["platform", "person"]).size()
    pool = people["iphone"]
    count, groups = len(people["android"]), people["android"].sum()
    rng = np.random.default_rng(20261215)
    picks = []
    while len(picks) < len(SEEDS):
        ix = rng.choice(len(pool), count, replace=False)
        if pool.to_numpy()[ix].sum() == groups:
            picks.append(pool.index.to_numpy()[ix])
    picks = np.array(picks)
    assert np.unique(np.sort(picks), axis=0).shape[0] == len(SEEDS)
    changed = np.stack([dev.person.isin(ids) for ids in picks])
    validation = (dev.platform.to_numpy() == "iphone")[None, :] & ~changed
    assert np.all(validation.sum(axis=1) == 162)
    assert np.all(changed.sum(axis=1) == 210)
    rows = []
    for k, seed in enumerate(SEEDS):
        for person, ix in dev.groupby("person").indices.items():
            rows.append(dict(seed=seed, person=person, groups=len(ix)//3,
                             real_changed=int(dev.platform.iloc[ix[0]] == "android"),
                             synthetic_changed=int(changed[k, ix[0]]),
                             scored=int(validation[k, ix[0]])))
    save(pd.DataFrame(rows), "diagnostics/scale_assignments.csv")
    return changed, validation


def alternatives(cache, dev):
    folder = cache / PRIVATE
    source = pd.read_csv(folder / "candidates.csv").iloc[dev.record].reset_index(drop=True)
    assert np.array_equal(source.person, dev.person)
    extractor = feature_function(cache)
    out = np.full((len(dev), 3, 66), np.nan, np.float32)
    for row in source[source.platform == "iphone"].itertuples():
        raw = np.loadtxt(folder / "raw" / f"{row.person:02}_{row.timestamp}_acc.dat")
        for slot in range(3):
            x = window_values(raw, slot)
            frame = pd.DataFrame(x*G, columns=["X", "Y", "Z"])
            out[row.Index, slot] = extractor(frame, 0, 80).iloc[0].to_numpy()
    return out.reshape(-1, 66)


def per_platform():
    t = pd.read_csv(HERE / "accuracy_changes.csv")
    t = t[(t.group == "person") & (t["mode"] == "trees128")]
    rng = np.random.default_rng(2718)
    rows = []
    measures = ["A_change", "B_change", "excess"]
    results = []
    for platform, df in t.groupby("platform"):
        n = len(df)
        x = df[measures].to_numpy()
        res = rng.multinomial(n, np.full(n, 1/n), size=2000) @ x / n
        results.append((x.mean(axis=0), res))
        for j, name in enumerate(measures):
            rows.append(dict(platform=platform, contrast=name, participants=n, mean=x[:, j].mean(),
                             p025=np.quantile(res[:, j], .025), p975=np.quantile(res[:, j], .975),
                             positive=(x[:, j]>1e-10).sum(), negative=(x[:, j]<-1e-10).sum()))
    assert sorted(t.platform.unique()) == ["android", "iphone"]
    diff, b = (i-a for a, i in zip(*results))
    for j, name in enumerate(measures):
        rows.append(dict(platform="iphone_minus_android", contrast=name, participants=len(t),
                         mean=diff[j], p025=np.quantile(b[:, j], .025), p975=np.quantile(b[:, j], .975)))
    save(pd.DataFrame(rows), "diagnostics/scale_person.csv")


def run(cache):
    OUT.mkdir(exist_ok=True)
    dev = meta("dev")
    fit.initialize(cache / PRIVATE, "inner")
    phone = dev.platform.to_numpy() == "iphone"
    assert np.array_equal(fit.EDGE[0, phone], fit.EDGE[1, phone])
    assert np.array_equal(fit.X[0, phone], fit.X[1, phone])
    changed, keep = assignments(dev)
    alt = alternatives(cache, dev)
    pred = np.full((len(SEEDS), 2, 10, len(dev), 2), -1, np.int8)
    for turn in range(6):
        d, r = divmod(turn, 3)
        tr, a, b = layout(fit.GROUPS[d, r])
        train_g = fit.X[1].reshape(-1, 119)[tr]
        train_native = fit.X[0].reshape(-1, 119)[tr]
        assert np.any(train_g != train_native, axis=1).sum() == 280
        for k, seed in enumerate(SEEDS):
            shift = changed[k, tr//3]
            assert shift.sum() == 280 and np.all(~keep[k, tr[shift]//3])
            x = train_g.copy()
            x[shift, :66] = alt[tr[shift]]
            assert np.isfinite(x).all() and np.any(x != train_g, axis=1).sum() == 280
            assert np.array_equal(train_g[:, 66:], x[:, 66:])
            model = fit.forest(seed, 1).fit(x, fit.Y[tr//3])
            for side, idx in enumerate((a, b)):
                selected = idx[keep[k, idx]]
                assert len(selected) == 54 and phone[selected].all()
                z = fit.EDGE[1, selected].reshape(-1, 119)
                p = model.predict(z).reshape(len(selected), 5, 2)
                dest = pred[k, d, side*5:side*5+5]
                dest[:, selected, :] = p.swapaxes(0, 1)
        print("Reassigned scales", turn+1, "of 6", flush=True)
    assert np.array_equal((pred>=0).all(axis=(1, 2, 4)), keep)
    fit.persist(OUT / "scale_replay.npz", pred=pred, eligible=keep, seeds=SEEDS)
    with np.load(fit.key("roles", -1)) as archive:
        stored = archive["pred"][:, 0]
    table = []
    for k, seed in enumerate(SEEDS):
        v = keep[k]
        actual = fit.Y[v, None]
        accuracy = [100*(arr[:, :, v, :] == actual).mean(axis=(0, 2, 3))
                    for arr in (stored[:, 1, k], stored[:, 0, k], pred[k])]
        for name, gap in zip(("real_minus_g", "synthetic_minus_g", "real_minus_synthetic"),
                             (accuracy[1]-accuracy[0], accuracy[2]-accuracy[0], accuracy[1]-accuracy[2])):
            a = gap[3]-gap[0]
            b = gap[8]-gap[5]
            table.append(dict(seed=seed, contrast=name, A_change=a, B_change=b, excess=a-b,
                              **dict(zip(VIEWS[:-1], gap))))
    t = pd.DataFrame(table)
    save(t, "diagnostics/scale_by_seed.csv")
    rows = []
    for name, data in t.groupby("contrast"):
        for col in ["A0", "A83", "B0", "B83", "A_change", "B_change", "excess"]:
            z = data[col].to_numpy()
            rows.append(dict(contrast=name, metric=col, mean=z.mean(), p025=np.quantile(z, .025),
                             p975=np.quantile(z, .975), positive=(z>1e-10).sum(), negative=(z<-1e-10).sum(),
                             assignments=len(z)))
    save(pd.DataFrame(rows), "diagnostics/scale_summary.csv")
    per_platform()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.cache)
