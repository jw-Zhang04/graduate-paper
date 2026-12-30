from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

OUT = Path(__file__).resolve().parent
V = OUT.parent
DOT = V.parents[2] / "archives/HAR_20261230/dot"
SOURCE = DOT / "06_static_recipient_probe/source"
N = V / "xai_new_20261230/natural_boundary_20261230"
DATA = V.parents[2] / "data"
LIB = ["AICOS", "MOT", "WISDM"]
ARMS = "LS10 P3 M3 S3 P6 M6 S6".split()
FILES = {
    "AICOS": "AICOS-HAR_24304932_leg.zip",
    "MOT": "MotionSense_A_DeviceMotion.zip",
    "WISDM": "WISDM_507.zip",
    "KU": "KU-HAR_v5_raw.zip",
}
LABELS = {
    "AICOS": "walk run up down sit stand",
    "MOT": "down up walk run stand sit",
    "KU": "down up walk run stand sit",
    "WISDM": "walk run stairs sit stand",
}


def samples(ts, xyz, starts):
    """Interpolate only inside each two second window (no cross-window samples)."""
    values = []
    for start in starts:
        i, j = np.searchsorted(ts, [start, start + 2_000_000_000])
        ticks = ts[i:j] - start
        assert j - i >= 32 and np.diff(ticks, prepend=0, append=2_000_000_000).max() <= 150_000_000
        values.append(np.stack([np.interp(np.arange(100) * 20_000_000, ticks, a) for a in xyz[i:j].T], 1))
    return np.asarray(values)


def accel(ds, t, e):
    # The selected rows contain only folds 1/2/3. Read just those subjects.
    x = np.empty((len(t), 100, 3), np.float32)
    y = np.empty((len(e), 100, 3), np.float32)
    with ZipFile(DATA / FILES[ds]) as z:
        if ds == "MOT":
            x = np.empty((len(t), 3, 100), np.float32).transpose(0, 2, 1)
            for (p, k, j), g in t.groupby(["person", "y", "trial"]):
                act = ("dws", "ups", "wlk", "jog", "std", "sit")[k]
                f = pd.read_csv(z.open(f"A_DeviceMotion_data/{act}_{j}/sub_{p}.csv"))
                a = np.column_stack([f["gravity." + u] + f["userAcceleration." + u] for u in "xyz"])
                x[g.index] = a[g.start.to_numpy()[:, None] + np.arange(100)]
            ix = pd.Index(t.manifest_row).get_indexer(e.paired_row)
            assert min(ix) >= 0
            np.testing.assert_array_equal(
                t.iloc[ix][["person", "trial", "start", "y"]], e[["person", "trial", "start", "y"]]
            )
            y[:] = x[ix]
        elif ds == "WISDM":
            for p in e.person.unique():

                def read(sensor):
                    b = z.read(f"wisdm-dataset/raw/phone/{sensor}/data_{p}_{sensor}_phone.txt")
                    d = pd.read_csv(BytesIO(b.replace(b";", b"")), header=None)
                    assert d[0].eq(p).all()
                    return [d.loc[d[1] == c, 2:].drop_duplicates() for c in "ABCDE"]

                for k, (a, g) in enumerate(zip(read("accel"), read("gyro"))):
                    ts = a[2].to_numpy()
                    start = max(ts[0], g.iloc[0, 0])
                    for frame, buf in [(t, x), (e, y)]:
                        q = frame[(frame.person == p) & (frame.y == k)]
                        ss = start + q.window * 2_000_000_000 if frame is t else q.start_ns
                        buf[q.index] = samples(ts, a.iloc[:, 1:].to_numpy(), ss)
        else:
            if ds == "KU":
                paths = {
                    (Path(v).name, int(v.split("/")[1].split(".")[0])): v
                    for v in z.namelist()
                    if v.endswith(".csv")
                }
            for (k, name), q in e.groupby(["y", "name" if ds == "AICOS" else "file"]):
                if ds == "AICOS":
                    a = np.loadtxt(z.open(f"AICOS-HAR/{name}/Accelerometer.txt"), delimiter=",")
                else:
                    f = paths[name, (16, 15, 11, 14, 0, 1)[k]]
                    a = pd.read_csv(z.open(f), header=None, usecols=range(4)).to_numpy()
                    a = a[np.argsort(a[:, 0], kind="stable")]
                    a[:, 0] *= 1e9
                ts, ix, counts = np.unique(
                    np.rint(a[:, 0]).astype("int64"), return_index=True, return_counts=True
                )
                xyz = np.add.reduceat(a[:, 1:], ix, axis=0) / counts[:, None]
                y[q.index] = samples(ts, xyz, q.start_ns)
            ix = pd.Index(e.paired_row[e.paired_row >= 0])
            assert ix.is_unique and set(ix) == set(t.manifest_row)
            x[:] = y[(e.paired_row >= 0).values][ix.get_indexer(t.manifest_row)]
    return [b / np.sqrt((b * b).mean((1, 2), keepdims=True)) for b in (x, y)]


def greedy(frame, x, names):
    x = x.reshape(len(x), 300).astype(float)
    rows = []
    for (p, dev), group in frame.groupby(["person", "device"]):
        for cp in ["walk_down", "walk_up", "walk_stairs", "sit_stand"]:
            u, v = cp.split("_")
            if v not in names:
                continue
            a, b = names.index(u), names.index(v)
            left, right = [group.index[group.y == k].to_numpy() for k in (a, b)]
            dist = cdist(x[left], x[right]) / np.sqrt(300)
            used = set()
            for idx in np.argsort(dist.ravel(), kind="stable"):
                i, j = divmod(idx, len(right))
                l, r = left[i], right[j]
                if l in used or r in used:
                    continue
                used.update((l, r))
                rows.append((p, dev, cp, a, b, l, r, dist[i, j]))
                if len(used) == 2 * min(dist.shape):
                    break
            assert len(used) == 2 * min(dist.shape)
    pairs = pd.DataFrame(rows, columns=["person", "device", "classpair", "a", "b", "i", "j", "distance"])
    pairs["fold"] = frame.fold.to_numpy()[pairs.i]
    return pairs


def rebuild(ds):
    t, e = [pd.read_csv(SOURCE / f"{ds}_{k}_source_rows.csv.gz") for k in ("train", "eval")]
    for frame in (t, e):
        frame["device"] = frame.name.str.split("/").str[-1] if ds == "AICOS" else "fixed"
        assert set(frame.fold) == {1, 2, 3} and frame.groupby("person").fold.nunique().max() == 1
    assert t.groupby("person").fold.first().equals(e.groupby("person").fold.first())
    train, near = [greedy(frame, wave, LABELS[ds].split()) for frame, wave in zip((t, e), accel(ds, t, e))]
    table = pd.read_csv(N / "frozen_pairs/source_thresholds.csv").query("ds==@ds")
    for row in table.itertuples():
        other = train[(train.fold != row.fold) & (train.classpair == row.classpair)]
        assert len(other) == row.source_pairs and other.person.nunique() == row.source_people
        threshold = other.groupby("person").distance.median().median()
        np.testing.assert_allclose(threshold, row.close_threshold, atol=2e-7, rtol=0)
    near = near.merge(
        table[["fold", "classpair", "close_threshold"]],
        on=["fold", "classpair"],
        validate="m:1",
        how="left",
    )
    near["close"] = near.distance <= near.close_threshold
    cov = pd.read_csv(N / "frozen_pairs/coverage.csv").query("ds==@ds and mode=='near'")
    for row in cov.itertuples():
        g = near[(near.fold == row.fold) & (near.classpair == row.classpair)]
        assert (len(g), g.close.sum(), g[g.close].person.nunique()) == (
            row.pairs,
            row.close_pairs,
            row.close_people,
        )
    return e, near


def score(ds):
    e, g = rebuild(ds)
    print(ds, "near/close", len(g), g.close.sum(), flush=True)
    i, j, a, b = (g[k].to_numpy() for k in ("i", "j", "a", "b"))
    rows = {}
    chapter = "07" if ds in ("MOT", "KU") else "17"
    absolute = pd.read_csv(next(DOT.glob(chapter + "*/results_three_lanes/absolute_person_seed.csv")))
    ref = absolute[absolute.ds == ds].set_index(["seed", "arm", "person"])
    for seed in (24101, 24102):
        pred = {arm: np.empty((len(e), e.y.nunique())) for arm in ARMS}
        for fold, group in e.groupby("fold"):
            (path,) = DOT.glob(f"*/endpoints/{ds}_T*_V{fold}_s{seed}/all_source_validation_logits.npz")
            with np.load(path, allow_pickle=False) as z:
                for col in ["manifest_row", "paired_row", "person", "y"]:
                    np.testing.assert_array_equal(
                        group[col], z["native_eval_row" if col == "manifest_row" else col]
                    )
                for arm in ARMS:
                    pred[arm][group.index] = z[arm]
        for arm, z in pred.items():
            assert np.isfinite(z).all()
            m, n = z[i, a] - z[i, b], z[j, a] - z[j, b]
            p = z.argmax(1)
            for person, frame in e.groupby("person"):
                y = frame.y.to_numpy()
                z0 = z[frame.index]
                k = z.shape[1]
                mat = np.bincount(k * y + p[frame.index], minlength=k * k).reshape(k, k)
                f1 = (200 * np.diag(mat) / (mat.sum(0) + mat.sum(1))).mean()
                loss = (np.logaddexp.reduce(z0, axis=1) - z0[np.arange(len(y)), y]).mean()
                np.testing.assert_allclose(
                    [f1, loss], ref.loc[(seed, arm, person), ["macroF1_pp", "NLL_nats"]], atol=2e-6, rtol=0
                )
            q = g.assign(
                rank=(1 + np.sign(m - n)) / 2,
                split=((m > 0) & (n < 0)) * 1.0,
                both=((p[i] == a) & (p[j] == b)) * 1.0,
                left=(m > 0) * 1.0,
                right=(n < 0) * 1.0,
            )
            keys = ["person", "classpair", "close"]
            # Exact mean over all permutations of the right endpoints, including fixed points.
            rates = q.groupby(keys + ["device"])[["left", "right"]].transform("mean")
            q["rematched"] = rates.left * rates.right
            q["excess"] = q.split - q.rematched
            rows[seed, arm] = q.groupby(keys)[["rank", "split", "both", "rematched", "excess"]].mean()
    return pd.concat(rows, names=["seed", "arm"])


def main():
    scores = pd.concat({ds: score(ds) for ds in LIB + ["KU"]}, names=["ds"])
    reported = pd.read_csv(N / "results/bootstrap.csv").query("scope=='near_close'")
    common = pd.read_csv(N / "results/close_minus_notclose_common_person_pair.csv")
    # Use identical draws for contrasts on the same roster, independent draws between libraries.
    streams = {ds: s for ds, s in zip(LIB + ["KU"], np.random.SeedSequence(20261230).spawn(4))}
    output = []
    diffs = {}
    for label in ["S6-M6", "M6-P6", "S3-M3", "M3-P3", "M6-LS10", "S6-LS10"]:
        a, b = label.split("-")
        diffs[label] = scores.xs(a, level="arm") - scores.xs(b, level="arm")
    diffs["axis_allocation_interaction"] = diffs["S6-M6"] - diffs["S3-M3"]
    diffs["axis_mass_interaction"] = diffs["M6-P6"] - diffs["M3-P3"]
    for label, delta in diffs.items():
        close = delta.xs(True, level="close")
        gap = (close - delta.xs(False, level="close")).dropna()
        for scope, values in [("close", close), ("close_minus_other", gap)]:
            by_seed = values.groupby(["ds", "person", "seed"]).mean()
            people = by_seed.groupby(["ds", "person"]).mean()
            if scope == "close" and label == "S6-M6":
                signs = by_seed.split.unstack()
                ref = (
                    pd.read_csv(N / "results/seed_sign_close_S6_M6_people.csv")
                    .set_index(["ds", "person"])
                    .sort_index()
                )
                np.testing.assert_allclose(signs, ref[["first", "second"]], atol=1e-10)
                a, b = np.sign(signs.where(signs.abs() > 1e-10, 0)).to_numpy().T
                cat = np.select(
                    [(a > 0) & (b > 0), (a < 0) & (b < 0), a * b < 0],
                    ["both_win", "both_lose", "reversal"],
                    default="tie",
                )
                print("Changed seed categories:", ref.index[cat != ref.category].tolist())
                print(pd.crosstab(signs.index.get_level_values("ds"), cat))
            if scope == "close_minus_other":
                ref = common[common.contrast == label].set_index(["ds", "person"]).sort_index()
                np.testing.assert_array_equal(ref.index, people.index)
                np.testing.assert_allclose(
                    ref[["rank", "split", "both"]], people[["rank", "split", "both"]], atol=1e-9
                )
            draws = {}
            for ds in LIB + ["KU", "main_equal"]:
                if ds != "main_equal":
                    g = people.loc[ds]
                    n = len(g)
                    rng = np.random.default_rng(streams[ds])
                    draws[ds] = g.to_numpy()[rng.integers(n, size=(10000, n))].mean(1)
                    est = g.mean()
                    seeds = by_seed.loc[ds].groupby("seed").mean()
                else:
                    n = sum(len(people.loc[d]) for d in LIB)
                    draws[ds] = np.mean([draws[d] for d in LIB], axis=0)
                    est = people.groupby("ds").mean().loc[LIB].mean()
                    seeds = by_seed.groupby(["ds", "seed"]).mean().loc[LIB].groupby("seed").mean()
                if scope == "close":
                    ref = reported[(reported.contrast == label) & (reported.dataset == ds)].set_index(
                        "metric"
                    )
                    assert (ref.n_people == n).all()
                    np.testing.assert_allclose(
                        ref.loc[["rank", "split", "both"], "mean"],
                        est[["rank", "split", "both"]],
                        atol=1e-9,
                    )
                lo, hi = np.quantile(draws[ds], [0.025, 0.975], axis=0)
                for k, metric in enumerate(est.index):
                    output.append(
                        [
                            scope,
                            label,
                            ds,
                            n,
                            metric,
                            est.iloc[k] * 100,
                            lo[k] * 100,
                            hi[k] * 100,
                            *list(100 * seeds[metric]),
                        ]
                    )
    result = pd.DataFrame(
        output,
        columns=[
            "scope",
            "contrast",
            "ds",
            "people",
            "metric",
            "mean_pp",
            "lo_pp",
            "hi_pp",
            "s24101_pp",
            "s24102_pp",
        ],
    )
    result.to_csv(OUT / "boundary_check.csv", index=False, float_format="%.6f")
    print(
        result.query("ds=='main_equal' and metric=='split' and scope=='close'")
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
