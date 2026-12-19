"""Build private, record-level context flags before signal QC or model scoring."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from cohort import MAG, PRIVATE, combinations, members

ACT = ["WALKING", "SITTING", "LYING_DOWN", "RUNNING", "BICYCLING",
       "STANDING_IN_PLACE", "STANDING_AND_MOVING"]
CARRY = ["PHONE_IN_POCKET", "PHONE_IN_HAND", "PHONE_IN_BAG"]
OFF = ["PHONE_ON_TABLE", "PHONE_AWAY_FROM_ME"]
STD = "raw_acc:magnitude_stats:std"
WATCH = "watch_acceleration:magnitude_stats:std"
KEY = ["person", "timestamp"]


def label_context(raw, mapping):
    # Original notebook order: later matching rules overwrite earlier ones.
    raw = raw.sort_values("timestamp").reset_index(drop=True)
    label = pd.Series(None, index=raw.index, dtype=object)
    hits = np.zeros(len(raw), dtype=int)
    for terms, name in mapping.items():
        matched = raw[list(terms)].eq(1).all(axis=1)
        hits += matched.to_numpy()
        label.loc[matched] = name
    # Participant-local run on the full timeline, before any candidate filtering.
    # An unmapped row or a gap >90 s interrupts continuity, even for the same class.
    boundary = label.isna() | label.ne(label.shift()) | raw.timestamp.diff().gt(90)
    return raw.assign(mapped=label, multi_rule=(hits > 1).astype(int), bout=boundary.cumsum())


def prior_proxy(d):
    # imu_intake_audit/extrasensory/activity.py uses the cleaned sit/walk labels.
    activity = ((d["label:SITTING"].eq(1) ^ d["label:FIX_walking"].eq(1))
                & np.isfinite(d[[MAG, STD]]).all(axis=1) & d[MAG].gt(0))
    # journal_discovery_20261202/label_relations/sensors.py uses original labels.
    sensors = ((d.WALKING.eq(1) | d.SITTING.eq(1)) & d[ACT].eq(1).sum(axis=1).eq(1)
               & (d[CARRY].eq(1).any(axis=1) ^ d[OFF].eq(1).any(axis=1))
               & d[[STD, WATCH]].notna().all(axis=1))
    # Eligibility in either earlier binary task, not evidence of raw-window reuse.
    return (activity | sensors).astype(int)


def main(cache):
    folder = cache / PRIVATE
    candidates = pd.read_csv(folder / "candidates.csv")
    mapping = combinations(cache)
    flags = []
    with ZipFile(cache / "original_labels.zip") as labels, ZipFile(cache / "features.zip") as features:
        labs, files = members(labels), members(features)
        for uid, rows in candidates.groupby("uid", sort=False):
            raw = pd.read_csv(labels.open(labs[uid]), compression="gzip")
            raw.columns = raw.columns.str.removeprefix("original_label:")
            timeline = label_context(raw, mapping)
            signals = pd.read_csv(features.open(files[uid]), compression="gzip",
                                  usecols=["timestamp", MAG, STD, WATCH, "label:SITTING", "label:FIX_walking"])
            d = (rows[KEY + ["label"]].merge(timeline, on="timestamp", validate="1:1")
                 .merge(signals, on="timestamp", validate="1:1"))
            assert len(d) == len(rows) and d.label.eq(d.mapped).all()
            flags.append(d[KEY + ["multi_rule", "bout"]].assign(prior_proxy=prior_proxy(d)))
    out = candidates[KEY].merge(pd.concat(flags), on=KEY, how="left", sort=False, validate="1:1")
    pd.testing.assert_frame_equal(out[KEY], candidates[KEY])
    assert not out.isna().any().any()
    out.to_csv(folder / "context.csv", index=False)
    print("Candidates, multiple rules, prior proxy:", len(out), out.multi_rule.sum(), out.prior_proxy.sum())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
