"""Check joins and time support. Keep sensor features and identifying fields off the worktree."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from design import HERE, PRIVATE, K, STARTS, LEVELS, save, plan, layout
from cohort import MAG, MFCC, BUFFER

sys.path.insert(0, str(HERE.parent))
from fixed_train_audio_20261202.experiment import window_values
from classifier.extract import G, feature_function
from audio_windows_20261202.run import summarize


def initialize(cache):
    global feature, limits
    limits = threadpool_limits(limits=1)
    feature = feature_function(cache)


def process(cache, row, folder=None):
    root = cache / PRIVATE if folder is None else folder
    stem = root / "raw" / f"{row['person']:02}_{int(row['timestamp'])}"
    audio = pd.read_csv(str(stem) + "_audio.dat", header=None).dropna(axis=1, how="all").to_numpy()
    raw = np.loadtxt(str(stem) + "_acc.dat")
    assert raw.shape[1] == 4 and audio.shape[1] == 13
    stats = dict(n_acc=len(raw), n_mfcc=len(audio))
    if not np.isfinite(raw).all() or not np.isfinite(audio).all():
        return "nonfinite", stats, None
    factor = G if row["platform"] == "android" else 1.
    magnitude = np.linalg.norm(raw[:, 1:], axis=1).mean() / factor
    m0 = audio[:, 0].mean()
    stats.update(diff_acc=abs(magnitude-row[MAG]), diff_audio=abs(m0-row[MFCC]))
    if not (np.isclose(magnitude, row[MAG], rtol=1e-4, atol=1e-4) and
            np.isclose(m0, row[MFCC], rtol=1e-4, atol=1e-4)):
        return "join", stats, None
    if len(audio) < 257:
        return "short_audio", stats, None
    times = raw[:, 0] - raw[0, 0]
    if len(raw) < 600 or times[-1] < 12:
        return "short_acc", stats, None
    if np.any(np.diff(times) <= 0):
        return "clock", stats, None
    gaps = []
    for start in (0, 4, 8):
        keep = (times >= start) & (times < start+4)
        if keep.sum() < 2:
            return "sparse", stats, None
        gaps.append(np.diff(np.r_[start, times[keep], start+4]).max())
    stats["gap"] = max(gaps)
    if stats["gap"] > .15:
        return "gap", stats, None

    acc = np.empty((3, 3, 66))
    for slot in range(3):
        v = window_values(raw, slot)
        rms = np.sqrt(np.mean(v**2))
        if rms <= 0:
            return "zero_rms", stats, None
        frame = pd.DataFrame(v, columns=["X", "Y", "Z"])
        def feats(x):
            return feature(x, 0, 80).iloc[0].to_numpy()
        acc[0, slot] = feats(frame)
        acc[1, slot] = feats(frame / factor) if factor != 1 else acc[0, slot]
        acc[2, slot] = feats(frame / rms)
    if not np.isfinite(acc).all():
        return "nonfinite_features", stats, None
    blocks = {s: summarize(audio[s:s+84]) for s in np.unique(STARTS)}
    shifts = np.stack([[blocks[s] for s in pair] for pair in STARTS])
    natural = np.stack([blocks[0], blocks[87], blocks[173]])
    return "ok", stats, (acc, natural, shifts)


def split(d, folder):
    grouped = d.groupby(["person", "label"])
    d["available"] = grouped.ok.transform("sum")
    d.loc[d.ok & (d.available < 4), "qc"] = "group_too_small"
    save(d.groupby(["platform", "qc"]).size().rename("records").reset_index(), "qc.csv")
    kept = d[d.qc == "ok"].copy()
    ids = kept.groupby(["person", "label"], sort=True)
    kept["group"] = ids.ngroup()
    kept["rank"] = ids.cumcount()
    kept["class_id"] = pd.factorize(kept.label, sort=True)[0]
    kept["part"] = np.where(kept["rank"] < 3, "dev", "locked")
    dev = kept[kept.part == "dev"]
    locked = kept[kept.part == "locked"]
    for frame in (dev, locked):
        assert frame.class_id.nunique() == K
        assert frame.group.nunique() == kept.group.nunique()
    assert dev.groupby("group").size().eq(3).all()
    assert (dev.groupby("group").timestamp.max() < locked.groupby("group").timestamp.min()).all()
    kept["later_all"] = (kept.timestamp > kept.person.map(dev.groupby("person").timestamp.max())).astype(int)
    same_bout = pd.MultiIndex.from_frame(kept[["person", "bout"]]).isin(
        pd.MultiIndex.from_frame(dev[["person", "bout"]]))
    kept["different_bout"] = (~same_bout).astype(int)
    lat_keys = kept[["person", "latitude"]].astype({"latitude": np.float32})
    same_lat = pd.MultiIndex.from_frame(lat_keys).isin(pd.MultiIndex.from_frame(lat_keys.loc[dev.index]))
    kept["different_lat"] = (~same_lat).astype(int)
    by_person = dev.groupby("person").timestamp.apply(np.array)
    kept["gap_dev"] = [np.min(np.abs(by_person[p]-t)) for p, t in zip(kept.person, kept.timestamp)]
    assert (kept.loc[kept.part == "locked", "gap_dev"] >= BUFFER).all()
    kept["hour_apart"] = (kept.gap_dev >= 3600).astype(int)
    kept.to_csv(folder / "manifest.csv", index=False)
    public = kept[["record", "person", "fold", "platform", "group", "label", "class_id", "rank", "part",
                   "later_all", "different_bout", "different_lat", "hour_apart", "multi_rule", "prior_proxy"]]
    if (HERE / "records.csv").is_file():
        pd.testing.assert_frame_equal(public.reset_index(drop=True), pd.read_csv(HERE / "records.csv"), check_dtype=False, check_exact=True)
    else:
        save(public, "records.csv")
    save(public.groupby(["label", "class_id", "fold", "part"]).agg(
        people=("person", "nunique"), records=("record", "size")).reset_index(), "support.csv")
    return kept


def audit_splits(dev, locked, curves):
    # Exact comparison at float32, the precision seen by ExtraTrees.
    a, n, s = curves["dev"]
    la, ln, _ = curves["locked"]
    roles = plan(dev)
    key = np.unique(np.concatenate((n.reshape(-1, 52), s.reshape(-1, 52), ln.reshape(-1, 52))),
                    axis=0, return_inverse=True)[1]
    natural = key[:n.size//52]
    shifted = key[n.size//52:(n.size+s.size)//52].reshape(s.shape[:-1])
    held = key[(n.size+s.size)//52:]
    split_rows, match = [], []
    for f in range(-1, 5):
        allowed = dev.fold.to_numpy() != f
        test = (locked.fold.to_numpy() == f) | (f == -1)
        if f >= 0:
            assert set(dev.person[allowed]).isdisjoint(locked.person[test])
        split_rows.append(dict(panel=f, dev_people=dev.person[allowed].nunique(),
                               dev_classes=dev.class_id[allowed].nunique(), dev_records=allowed.sum(),
                               held_people=locked.person[test].nunique(), held_classes=locked.class_id[test].nunique(),
                               held_records=test.sum(), matched_mfcc=np.isin(
                                   held.reshape(-1, 3)[test], natural.reshape(-1, 3)[allowed]).sum()))
        for direction, rotation in np.ndindex(2, 3):
            r = roles[direction, rotation]
            train, aa, bb = layout(r[allowed[r[:, 0]]])
            assert set(train//3).isdisjoint(bb)
            assert (train[np.isin(train//3, aa)] % 3 == 1).all()
            assert allowed[train//3].all() and allowed[aa].all() and allowed[bb].all()
            for side, idx in zip("AB", (aa, bb)):
                ties = np.isin(shifted[idx], natural[train]).sum(axis=(0, 2))
                for h, t in zip(LEVELS, ties):
                    match.append((f, direction, rotation, side, h, len(idx)*2, t))
                if side == "A":
                    assert ties[-1] == 2*len(idx)
    save(pd.DataFrame(split_rows), "split_audit.csv")
    save(pd.DataFrame(match, columns=["panel", "direction", "round", "side", "h", "windows", "ties"]),
         "audio_matches.csv")
    dup = []
    for u in range(3):
        left = a[:, u].reshape(-1, 66)
        right = la[:, u].reshape(-1, 66)
        ids = np.unique(np.concatenate([left, right]), axis=0, return_inverse=True)[1]
        dup.append((u, len(left), len(right), np.isin(ids[len(left):], ids[:len(left)]).sum(),
                    len(left)-len(np.unique(ids[:len(left)]))))
    save(pd.DataFrame(dup, columns=["unit_id", "dev_windows", "held_windows", "held_matches", "dev_duplicates"]),
         "motion_matches.csv")


def prepare(cache, jobs, probe):
    folder = cache / PRIVATE
    d = pd.read_csv(folder / "candidates.csv")
    context = pd.read_csv(folder / "context.csv")
    pd.testing.assert_frame_equal(d[["person", "timestamp"]], context[["person", "timestamp"]])
    d = d.merge(context, on=["person", "timestamp"], validate="1:1")
    d["record"] = np.arange(len(d))
    assert d.sort_values("timestamp").groupby("person").timestamp.diff().min() >= BUFFER
    assert d.old_gap.min() >= BUFFER and not d.duplicated(["uid", "timestamp"]).any()
    assert d.groupby("person").fold.nunique().max() == 1
    rows = d.head(probe).to_dict(orient="records") if probe else d.to_dict(orient="records")
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize, initargs=(cache,)) as pool:
        result = list(pool.map(process, repeat(cache), rows, chunksize=4))
    if probe:
        print("Signal-only probe", pd.Series([r[0] for r in result]).value_counts().to_dict())
        return
    d["qc"] = [r[0] for r in result]
    d["ok"] = d.qc.eq("ok")
    stats = pd.DataFrame([r[1] for r in result])
    pd.concat([d, stats], axis=1).to_csv(folder / "qc.csv", index=False)
    print(d.qc.value_counts().to_string(), "Max join errors", stats[["diff_acc", "diff_audio"]].max().tolist())
    assert not (d.qc == "join").any(), "Inspect agreement with published summaries before training"
    kept = split(d, folder)
    curves = {}
    for part, frame in kept.groupby("part", sort=False):
        data = [result[i][2] for i in frame.record]
        acc, natural, shifts = [np.array(m, dtype=np.float32) for m in zip(*data)]
        curves[part] = (acc, natural, shifts)
        assert np.isfinite(acc).all() and np.isfinite(shifts).all()
        assert np.array_equal(shifts[:, 0], natural[:, [0, 2]])
        assert np.array_equal(shifts[:, -1, 0], natural[:, 1])
        assert np.array_equal(shifts[:, -1, 1], natural[:, 1])
        iphone = (frame.platform == "iphone").to_numpy()
        assert np.array_equal(acc[iphone, 0], acc[iphone, 1])
        dst = dict(acc=acc, natural=natural, latitude=frame.latitude.to_numpy(np.float32),
                   record=frame.record.to_numpy())
        if part == "dev":
            dst["shifts"] = shifts
        np.savez_compressed(folder / f"{part}.npz", **dst)
        print(part, len(frame), "people", frame.person.nunique(), "groups", frame.group.nunique())
    audit_splits(*(kept[kept.part == part].reset_index(drop=True) for part in ("dev", "locked")), curves)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cache", type=Path)
    p.add_argument("--jobs", type=int, default=6)
    p.add_argument("--probe", type=int, help="QC first N only, without saving any files")
    args = p.parse_args()
    prepare(args.cache, args.jobs, args.probe)
