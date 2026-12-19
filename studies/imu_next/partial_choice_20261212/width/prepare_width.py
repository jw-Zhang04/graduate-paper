"""Fixed-position MFCC support expansion. No model fitting or downloads."""
import argparse
import os
from pathlib import Path
import sys

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prepare import summarize

LENGTHS = np.array([84, 168, 257], dtype=np.int64)
STARTS = np.array([[0, 87, 173], [0, 45, 89], [0, 0, 0]], dtype=np.int64)
COUNTS = {"dev": 582, "locked": 512, "transfer": 419}


def sources(root, part):
    identity = ["record", "person", "timestamp"]
    if part == "transfer":
        folder = root / "transfer"
        data = pd.read_csv(folder / "qc.csv", usecols=identity + ["qc"])
        data = data[data.qc == "ok"]
        public = pd.read_csv(HERE.parent / "transfer" / "tests.csv", usecols=["record", "person"])
        path = folder / "natural.npz"
    else:
        folder = root
        data = pd.read_csv(folder / "manifest.csv", usecols=identity + ["part", "qc"])
        data = data[(data.part == part) & (data.qc == "ok")]
        public = pd.read_csv(HERE.parent / "records.csv", usecols=["record", "person", "part"])
        public = public[public.part == part]
        path = root / f"{part}.npz"
    with np.load(path) as saved:
        record, natural = saved["record"], saved["natural"]
    assert record.shape == (COUNTS[part],) and len(np.unique(record)) == len(data) == len(record)
    assert natural.shape == (len(record), 3, 52) and natural.dtype == np.float32
    np.testing.assert_array_equal(public.record, record)
    data = data.set_index("record", verify_integrity=True).loc[record]
    np.testing.assert_array_equal(data.person, public.person)
    return folder / "raw", data, record, natural


def extract(raw, data):
    audio = np.empty((3, len(data), 3, 52), dtype=np.float32)
    sizes = []
    for index, row in enumerate(data.itertuples()):
        path = raw / f"{row.person:02}_{int(row.timestamp)}_audio.dat"
        frames = pd.read_csv(path, header=None).dropna(axis=1, how="all").to_numpy()
        assert frames.shape[1] == 13 and len(frames) >= 257 and np.isfinite(frames).all()
        sizes.append(len(frames))
        for i, (length, starts) in enumerate(zip(LENGTHS, STARTS)):
            blocks = {s: summarize(frames[s:s+length]) for s in np.unique(starts)}
            audio[i, index] = np.stack([blocks[s] for s in starts])
    assert np.isfinite(audio).all()
    return audio, sizes


def support(part, natural, audio, sizes):
    for length, starts, values in zip(LENGTHS, STARTS, audio):
        membership = (np.arange(257) >= starts[:, None]) & (np.arange(257) < starts[:, None]+length)
        np.testing.assert_array_equal(membership.sum(axis=1), [length] * 3)
        natural_ids = STARTS[0, :, None] + np.arange(84)
        assert np.take_along_axis(membership, natural_ids, axis=1).all()
        same = values == natural
        row = dict(part=part, length=length, records=len(natural), windows=3*len(natural),
                   min_source_frames=min(sizes), max_source_frames=max(sizes),
                   start_t1=starts[0], start_t2=starts[1], start_t3=starts[2],
                   covers_original84_windows=3*len(natural), unique_frames_per_record=membership.any(axis=0).sum(),
                   shared_all=membership.all(axis=0).sum(), equals_natural_windows=same.all(axis=-1).sum(),
                   equals_natural_values=same.sum(), values_checked=same.size)
        for i, j in ((0, 1), (1, 2), (0, 2)):
            row[f"shared_t{i+1}_t{j+1}"] = (membership[i] & membership[j]).sum()
            row[f"equal52_t{i+1}_t{j+1}"] = (values[:, i] == values[:, j]).all(axis=1).sum()
        yield row


def main(cache):
    root = cache / HERE.parent.name
    batches, keys, rows = {}, set(), []
    for part in COUNTS:
        raw, data, record, natural = sources(root, part)
        ids = set(zip(data.person, data.timestamp))
        assert len(ids) == len(data) and keys.isdisjoint(ids)
        keys.update(ids)
        audio, sizes = extract(raw, data)
        np.testing.assert_array_equal(audio[0], natural)
        for slot in (1, 2):
            np.testing.assert_array_equal(audio[2, :, 0], audio[2, :, slot])
        rows.extend(support(part, natural, audio, sizes))
        batches[part] = dict(record=record, audio=audio, lengths=LENGTHS)
        print(part, audio.shape, audio.dtype, "84-frame values verified:", natural.size, flush=True)

    # Record numbers are local to the source cohort. Use distinct global owners here.
    owners = np.repeat(np.arange(len(keys)), 3)
    for i, length in enumerate(LENGTHS):
        vectors = np.concatenate([v["audio"][i] for v in batches.values()]).reshape(-1, 52)
        ids = np.unique(vectors, axis=0, return_inverse=True)[1].reshape(-1)
        pairs = np.unique(np.column_stack((ids, owners)), axis=0)
        shared = np.bincount(pairs[:, 0])[ids] > 1
        start = 0
        for row in (r for r in rows if r["length"] == length):
            stop = start + row["windows"]
            row["equal52_other_record_windows"] = shared[start:stop].sum()
            start = stop
        assert start == len(shared)

    dest = root / "width"
    dest.mkdir(exist_ok=True)
    for part, arrays in batches.items():
        target = dest / f"{part}.npz"
        if not target.exists():
            np.savez_compressed(target, **arrays)
        with np.load(target) as check:
            assert set(check.files) == set(arrays)
            for field, expected in arrays.items():
                assert check[field].dtype == expected.dtype
                np.testing.assert_array_equal(check[field], expected)
    pd.DataFrame(rows).to_csv(HERE / "width_support.csv", index=False)
    print("Disjoint recording identities:", len(keys), "all three saved arrays verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
