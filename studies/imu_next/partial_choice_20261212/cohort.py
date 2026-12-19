"""Select unseen ExtraSensory recordings and fetch only the chosen public ZIP members."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
from threading import local
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from classifier.select_records import combinations, members, platform_map
from fetch_sample import directory, read_member, session

BUFFER = 600
MAX_RECORDS = 6
MAG = "raw_acc:magnitude_stats:mean"
MFCC = "audio_naive:mfcc0:mean"
PRIVATE = "partial_choice_20261212"


def spread(times, blocked, rng):
    """Earliest feasible chain, then uniformly subsample its members."""
    times = np.sort(times)
    if len(blocked):
        keep = np.ones(len(times), dtype=bool)
        for other in blocked:
            keep &= np.abs(times - other) >= BUFFER
        times = times[keep]
    selected = []
    for t in times:
        if not selected or t - selected[-1] >= BUFFER:
            selected.append(t)
    if len(selected) > MAX_RECORDS:
        selected = sorted(rng.choice(selected, MAX_RECORDS, replace=False))
    return selected


def select(cache):
    folder = cache / PRIVATE
    folder.mkdir(exist_ok=True)
    old = pd.read_csv(cache / "attoumi_sample.csv")
    openings = pd.read_csv(cache / "selected.csv")
    mapping = combinations(cache)
    platforms = platform_map(cache)
    with ZipFile(cache / "partition.zip") as archive:
        folds = {uid: int(re.search(r"fold_(\d+)", name)[1]) for name in archive.namelist()
                 if "_test_" in name for uid in archive.read(name).decode().split()}
    rng = np.random.default_rng(20261212)
    groups = []
    eligible_count = 0
    with (ZipFile(cache / "original_labels.zip") as labels, ZipFile(cache / "locations.zip") as gps,
          ZipFile(cache / "features.zip") as features):
        labs, locs, files = map(members, (labels, gps, features))
        for person, uid in enumerate(sorted(files), 1):
            if uid not in locs:
                continue
            d = pd.read_csv(labels.open(labs[uid]), compression="gzip")
            d.columns = d.columns.str.removeprefix("original_label:")
            d["label"] = None
            for terms, label in mapping.items():
                d.loc[d[list(terms)].eq(1).all(axis=1), "label"] = label
            loc = pd.read_csv(gps.open(locs[uid]), compression="gzip").dropna(subset=["latitude"])
            signal = pd.read_csv(features.open(files[uid]), compression="gzip",
                                 usecols=["timestamp", MAG, MFCC])
            prior = old.loc[old.uid == uid, "timestamp"].tolist()
            first_rows = openings.loc[openings.person_order == person, "feature_row"]
            prior.extend(signal.loc[first_rows, "timestamp"].tolist())
            candidates = (d[["timestamp", "label"]].dropna()
                          .merge(loc[["timestamp", "latitude"]], validate="1:1")
                          .merge(signal.dropna(), validate="1:1").sort_values("timestamp"))
            eligible_count += len(candidates)
            if candidates.empty:
                continue
            candidates["old_gap"] = np.min(np.abs(candidates.timestamp.to_numpy()[:, None]
                                                   - np.asarray(prior)), axis=1)
            candidates = candidates[candidates.old_gap >= BUFFER].set_index("timestamp")
            # Scarce activities choose first, before any predictive features or outcomes are scored.
            blocked = []
            order = candidates.groupby("label").size().sort_values(kind="stable")
            for label in order.index:
                rows = candidates[candidates.label == label]
                chosen = spread(rows.index.to_numpy(), blocked, rng)
                if len(chosen) < 4:
                    continue
                blocked.extend(chosen)
                groups.append(rows.loc[chosen].reset_index().assign(
                    person=person, uid=uid, platform=platforms[uid], fold=folds[uid]))
    table = pd.concat(groups, ignore_index=True).sort_values(["person", "label", "timestamp"])
    assert not table.duplicated(["uid", "timestamp"]).any()
    assert table.sort_values("timestamp").groupby("person").timestamp.diff().min() >= BUFFER
    assert (table.old_gap >= BUFFER).all()
    path = folder / "candidates.csv"
    if path.exists():
        pd.testing.assert_frame_equal(pd.read_csv(path), table.reset_index(drop=True))
    else:
        table.to_csv(path, index=False)
    print("Eligible, sampled, people, groups:", eligible_count, len(table), table.person.nunique(), len(groups))
    print(pd.crosstab(table.drop_duplicates(["person", "label"]).label,
                      table.drop_duplicates(["person", "label"]).fold, margins=True))
    print(table.groupby(["person", "label"]).size().value_counts())


def fetch(cache, jobs, folder=None):
    folder = cache / PRIVATE if folder is None else folder
    candidates = pd.read_csv(folder / "candidates.csv")
    dest = folder / "raw"
    dest.mkdir(exist_ok=True)
    worker = local()
    for sensor, suffix in [("audio", "audio"), ("raw_acc", "acc")]:
        with session() as connection:
            index = directory(connection, cache, sensor)
        rows = list(candidates.itertuples(index=False))
        missing = [(r.person, int(r.timestamp)) for r in rows if (r.uid, r.timestamp) not in index]
        if missing:
            raise ValueError(f"{sensor}: {len(missing)} selected records absent from release directory")

        def download(row):
            entry = index[row.uid, int(row.timestamp)]
            target = dest / f"{row.person:02}_{int(row.timestamp)}_{suffix}.dat"
            if target.exists() and target.stat().st_size == entry.file_size:
                return "cached"
            if not hasattr(worker, "connection"):
                worker.connection = session()
            data = read_member(worker.connection, sensor, entry)
            temp = target.with_suffix(".partial")
            temp.write_bytes(data)
            temp.replace(target)
            return "fetched"

        print(sensor, "requested", len(rows), flush=True)
        fetched = int(download(rows[0]) == "fetched")
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            for start in range(1, len(rows), 50):
                batch = rows[start:start+50]
                fetched += sum(s == "fetched" for s in pool.map(download, batch))
                print(sensor, start + len(batch), "ready,", fetched, "new", flush=True)
        del index


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("step", choices=["select", "fetch"])
    parser.add_argument("--jobs", type=int, default=5)
    args = parser.parse_args()
    if args.step == "select":
        select(args.cache)
    else:
        fetch(args.cache, args.jobs)
