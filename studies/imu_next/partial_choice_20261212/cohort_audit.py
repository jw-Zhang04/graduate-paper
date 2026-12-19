"""Reconcile participant identities via the original private inventory, never via dense public IDs."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

from design import HERE, PRIVATE, meta, save
from cohort import BUFFER, MAG, MFCC, members
from fixed_train_audio_20261202.experiment import review_table, restrict


def historical(cache):
    sample = pd.read_csv(cache / "attoumi_sample.csv")
    d = review_table("window_inventory.csv")
    assert np.array_equal(d.person, sample.person.iloc[d.record])
    assert np.array_equal(d.label, sample.classe.iloc[d.record])
    # Only the number of released audio frames is needed to reconstruct the historical support.
    valid = {}
    for rec in d.record.unique():
        r = sample.iloc[rec]
        path = cache / "attoumi_raw" / f"{r.person:02}_{r.timestamp}_audio.dat"
        with path.open("rb") as stream:
            valid[rec] = sum(bool(line.strip()) for line in stream) >= 257
    ids, plans = restrict(d, d.record.map(valid).to_numpy())
    first = d.iloc[ids]
    public = pd.read_csv(HERE.parent/"fixed_audio_learners_20261203"/"test_index.csv")
    np.testing.assert_array_equal(pd.factorize(first.person, sort=True)[0], public.person)
    np.testing.assert_array_equal(pd.factorize(first.record)[0], public.record)
    np.testing.assert_array_equal(first.win, public.slot)
    used = np.unique(np.concatenate([ids]+[tr for tr, _ in plans]))
    group = d.iloc[used].drop_duplicates("record")
    last = group[group.groupby(["person", "label"]).record.transform("size") == 3]
    old_test = pd.read_csv(HERE.parent/"outer_record_choice_20261203"/"test_index.csv")
    assert len(last)*3 == len(old_test) and last.person.nunique() == old_test.person.nunique() == 50
    expected = old_test.groupby("person").size()
    np.testing.assert_array_equal(last.groupby("person").size().to_numpy()*3, expected.to_numpy())
    return sample, first, last


def audit(cache):
    sample, first, last = historical(cache)
    folder = cache / PRIVATE
    pool = pd.read_csv(folder / "candidates.csv")
    data = pd.read_csv(folder / "manifest.csv")
    assert set(data.person).issubset(sample.person)
    prior = set(zip(sample.person, sample.timestamp))
    opening = pd.read_csv(cache / "selected.csv")
    with ZipFile(cache / "features.zip") as archive:
        directory = members(archive)
        for i, uid in enumerate(sorted(directory), 1):
            timestamps = pd.read_csv(archive.open(directory[uid]), compression="gzip", usecols=["timestamp"])
            for idx in opening.loc[opening.person_order == i, "feature_row"]:
                prior.add((i, timestamps.timestamp.iloc[int(idx)]))
    prior_frame = pd.DataFrame(sorted(prior), columns=["person", "timestamp"])
    gaps = []
    for i, block in pool.groupby("person"):
        t = block.timestamp.to_numpy()
        older = prior_frame.loc[prior_frame.person == i, "timestamp"].to_numpy()
        gaps.extend(np.min(np.abs(t[:, None]-older), axis=1))
    np.testing.assert_array_equal(gaps, pool.old_gap)
    assert min(gaps) >= BUFFER
    assert not (set(zip(data.person, data.timestamp)) & prior)
    groups = set(zip(data.person, data.label))
    out = []
    for name, old in (("historical_sample", sample.rename(columns={"classe":"label"})),
                      ("historical_pairs", first), ("historical_triples", last)):
        keys = set(zip(old.person, old.label))
        out.append(dict(cohort=name, people=old.person.nunique(), groups=len(keys),
                        common_people=len(set(old.person)&set(data.person)), common_groups=len(keys&groups),
                        common_recordings=0))
    save(pd.DataFrame(out), "historical_support.csv")
    print(pd.DataFrame(out).to_string(index=False))
    qc = pd.read_csv(folder / "qc.csv")
    locked = data[data.part == "locked"]
    dev = data[data.part == "dev"]
    assert np.array_equal(dev.record, meta("dev").record)
    assert np.array_equal(locked.record, meta("locked").record)
    flow = []
    for stage, frame in [("candidate", pool), ("quality", qc[qc.ok]), ("retained", data),
                         ("dev", dev), ("locked", locked)]:
        for os in ("all", "android", "iphone"):
            sub = frame if os == "all" else frame[frame.platform == os]
            flow.append(dict(stage=stage, platform=os, people=sub.person.nunique(),
                             groups=len(sub.drop_duplicates(["person","label"])),
                             classes=sub.label.nunique(), recordings=len(sub)))
    save(pd.DataFrame(flow), "cohort_flow.csv")
    measurements = dict(prior_union=len(prior), min_prior_gap=min(gaps),
                        within_person_min_gap=pool.sort_values("timestamp").groupby("person").timestamp.diff().min(),
                        locked_dev_min=locked.gap_dev.min(), locked_dev_median=locked.gap_dev.median(),
                        locked_dev_q25=locked.gap_dev.quantile(.25), locked_dev_q75=locked.gap_dev.quantile(.75),
                        locked_same_bout=(locked.different_bout == 0).sum(),
                        locked_same_latitude=(locked.different_lat == 0).sum(),
                        dev_multiple=dev.multi_rule.sum(), locked_multiple=locked.multi_rule.sum(),
                        dev_old_proxy=dev.prior_proxy.sum(), locked_old_proxy=locked.prior_proxy.sum(),
                        largest_acceleration_discrepancy=qc.diff_acc.max(), largest_mfcc0_discrepancy=qc.diff_audio.max())
    save(pd.DataFrame(measurements.items(), columns=["measure", "value"]), "join_audit.csv")
    print("Old unique records", len(prior), "min distance", min(gaps), "seconds")


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
