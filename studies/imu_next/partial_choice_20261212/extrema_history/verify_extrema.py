"""Audit the archived 2026-12-10 ExtraSensory audio selections. No fitting or new cohort."""
import argparse
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parents[1]
OLD = STUDIES / "acoustic_reuse_20261210"
sys.path.insert(0, str(STUDIES / "audio_windows_20261202"))
from run import restrict, summarize  # Old membership logic and exact audio feature order.

N = 84
START = np.array([0, 87, 173])
GRID = np.unique(np.r_[np.arange(0, 169, 8), START])
SHIFTS = (85, 64, 48, 32, 16, 8, 1, 0)
FOREIGN = ("foreign_near", "foreign_middle", "foreign_far")
CONDITIONS = tuple(f"shift_{d}" for d in SHIFTS) + FOREIGN


def read_old(cache):
    meta = pd.read_csv(STUDIES / "review_20261202/reference/window_inventory.csv")
    samples = pd.read_csv(cache / "attoumi_sample.csv")
    assert len(samples) == 1036 and not samples.duplicated(["uid", "timestamp"]).any()
    frames = {}
    for record, group in meta.groupby("record"):
        src = samples.iloc[record]
        assert group.person.eq(src.person).all() and group.label.eq(src.classe).all()
        key = f"{src.person:02}_{src.timestamp}"
        raw = pd.read_csv(cache / "attoumi_raw" / (key+"_audio.dat"), header=None)
        x = raw.dropna(axis=1).to_numpy()
        assert x.shape[1] == 13 and np.isfinite(x).all()
        # The earlier 52-column parent table summarizes an entire recording.
        summary = np.r_[x.mean(0), x.std(0), x.min(0), x.max(0)]
        with np.load(cache / "attoumi_features" / (key+".npz")) as data:
            np.testing.assert_allclose(data["mfcc"], summary, rtol=1e-10, atol=1e-10)
        np.testing.assert_array_equal(summarize(x), summary)
        frames[record] = x

    eligible = meta.record.map(lambda i: len(frames[i]) >= 257).to_numpy()
    test, plans = restrict(meta, eligible)
    assert len(test) == 1236 and all(len(train) == 1224 for train, _ in plans)
    assert np.array_equal(plans[0][1], ~plans[1][1])
    target = meta.iloc[test]
    ix = pd.read_csv(STUDIES / "fixed_audio_learners_20261203/test_index.csv")
    codes, originals = pd.factorize(target.record)
    np.testing.assert_array_equal(codes, ix.record)
    np.testing.assert_array_equal(target.win, ix.slot)
    np.testing.assert_array_equal(target.label, ix.label)
    np.testing.assert_array_equal(pd.factorize(target.person, sort=True)[0], ix.person)
    assert ix.pair.nunique() == 309 and ix.person.nunique() == 55
    assert ix.groupby("record").slot.nunique().eq(2).all()
    assert ix.groupby("record").size().eq(2).all()
    peer = np.full(len(originals), -1)
    for _, pair in ix.groupby("pair"):
        assert pair.person.nunique() == pair.class_id.nunique() == 1
        a, b = pair.record.unique()
        peer[a], peer[b] = b, a
    assert (peer >= 0).all()

    queries = pd.read_csv(OLD / "audio_pairs.csv")
    queries = queries[queries.condition.isin(CONDITIONS)]
    assert not queries.duplicated(["rotation", "record", "condition"]).any()
    assert len(queries) == 1854 * len(CONDITIONS)
    assert queries.groupby("condition").record.nunique().eq(618).all()
    return meta, frames, plans, codes, originals.to_numpy(), peer, queries


def votes(query, train):
    # Each channel contributes at most one vote for a given pair of rows.
    n = np.zeros((len(query), len(train)), np.uint8)
    for col in range(26, 39):
        lower = np.equal.outer(query[:, col], train[:, col])
        upper = np.equal.outer(query[:, col+13], train[:, col+13])
        n += lower | upper
    return n


def singleton_bank(x):
    """Post-hoc: only training-unique keys may vote; the query never enters counts."""
    kept = x.copy()
    for j in range(26, 52):
        _, where, freq = np.unique(x[:, j], return_inverse=True, return_counts=True)
        kept[freq[where] != 1, j] = np.nan  # never equal to any query value
    return kept


def inspect_false_sources(condition, frames, source, qstart, rec, start, query, x32, wrong, android):
    # Post-hoc attribution only. No frame or candidate is removed from the search.
    i, j = np.where(wrong)
    q0, t0 = qstart[i] == 0, start[j] == 0
    a = np.array([frames[v][0] for v in source[i]], dtype=np.float32).reshape(-1, 13)
    b = np.array([frames[v][0] for v in rec[j]], dtype=np.float32).reshape(-1, 13)
    both = q0 & t0
    first_match = a == b
    lo = (query[i, 26:39] == a) & (x32[j, 26:39] == b)
    hi = (query[i, 39:52] == a) & (x32[j, 39:52] == b)
    witnessed = (first_match & (lo | hi)).sum(1) >= 2
    return dict(condition=condition, queries=len(source), query_at_start=(qstart == 0).sum(),
                wrong_queries=wrong.any(1).sum(), wrong_queries_at_start=wrong[qstart == 0].any(1).sum(),
                wrong_pairs=len(i), same_record_pairs=(source[i] == rec[j]).sum(),
                both_at_start=both.sum(), both_at_start_equal13=(both & first_match.all(1)).sum(),
                both_at_start_two_extrema=(both & witnessed).sum(),
                both_at_start_android=(both & np.isin(source[i], android) & np.isin(rec[j], android)).sum())


def check_bank(meta, frames, plans, codes, original, peer, queries, rotation, part):
    train, seen = plans[part]
    anchors = np.unique(codes[seen])
    rec = meta.record.to_numpy()[train]
    start = START[(meta.win.to_numpy()[train]+rotation) % 3]
    assert len(anchors) == 309
    assert len(set(zip(rec, start))) == len(train)
    assert not np.isin(original[peer[anchors]], rec).any()
    rows = np.array([np.flatnonzero(rec == original[i]).item() for i in anchors])
    assert len(set(rows)) == 309

    def block(i, j):
        x = frames[i][j:j+N]
        assert len(x) == N
        z = summarize(x)
        assert np.array_equal(z[26:39], x.min(0)) and np.array_equal(z[39:], x.max(0))
        return z

    table = np.stack([block(i, j) for i, j in zip(rec, start)])
    x32 = table.astype(np.float32)
    filtered = singleton_bank(x32)
    android = meta.loc[meta.platform.eq("android"), "record"].unique()  # error audit only
    known64, known32 = set(map(tuple, table)), set(map(tuple, x32))
    scale = table.std(0)
    scale[scale == 0] = 1.
    reference = table[rows]
    # Recreate the donor ranking at the precision used to choose blocks, before forest conversion.
    donor_grid = np.stack([[block(original[peer[i]], j) for j in GRID] for i in anchors])
    d = np.sqrt(np.mean(((donor_grid - reference[:, None, :])/scale)**2, axis=-1))
    ordered = GRID[np.argsort(d, axis=1, kind="stable")]
    foreign_starts = dict(zip(FOREIGN, ordered[:, [0, len(GRID)//2, -1]].T))
    own = queries[(queries.rotation == rotation) & (queries.training_partition == part)]
    checked, false, supplement = [], [], []
    for condition in CONDITIONS:
        q = own[own.condition == condition].sort_values("record")
        np.testing.assert_array_equal(q.record, anchors)
        np.testing.assert_array_equal(q.reference_start, start[rows])
        if condition in FOREIGN:
            np.testing.assert_array_equal(q.donor_record, peer[anchors])
            np.testing.assert_array_equal(q.donor_start, foreign_starts[condition])
        else:
            direction = np.where((start[rows] == 0) | ((start[rows] == 87) & (anchors%2 == 0)), 1, -1)
            np.testing.assert_array_equal(q.donor_record, anchors)
            np.testing.assert_array_equal(q.donor_start, start[rows]+direction*int(condition[6:]))
        source = original[q.donor_record.to_numpy()]
        qstart = q.donor_start.to_numpy()
        test = np.stack([block(i, j) for i, j in zip(source, qstart)])
        np.testing.assert_allclose(np.sqrt(np.mean(((test-reference)/scale)**2, axis=1)),
                                   q.distance, rtol=1e-8, atol=1e-10)
        equal64 = np.array([tuple(v) in known64 for v in test])
        np.testing.assert_array_equal(equal64.astype(int), q.exact_in_train)

        # Search the complete bank without using provenance, activity or identity.
        query = test.astype(np.float32)
        count = votes(query, x32)
        original_count = votes(test, table)
        adjusted = votes(query, filtered)
        assert np.all(adjusted <= count)
        exact = np.array([tuple(v) in known32 for v in query])
        high = count.max(axis=1)
        unique = (count == high[:, None]).sum(axis=1) == 1

        # Determine ground truth only after computing votes, using recording plus frame interval.
        overlap = np.maximum(0, N-np.abs(qstart[:, None]-start)) * (source[:, None] == rec)
        np.testing.assert_array_equal(overlap.max(1), q.shared_frames)
        assert q.shared_frames.nunique() == 1
        h = int(q.shared_frames.iloc[0])
        truth = overlap > 0
        assert np.all(truth.sum(1) == int(h > 0))
        false.append(inspect_false_sources(condition, frames, source, qstart, rec, start, query,
                                            x32, (count >= 2) & ~truth, android))
        peak = adjusted.max(axis=1)
        alarm2 = peak >= 2
        winner = alarm2 & ((adjusted == peak[:, None]).sum(1) == 1)
        correct = winner & truth[np.arange(len(q)), adjusted.argmax(axis=1)]
        mismatches = (adjusted >= 2) & ~truth
        supplement.append(pd.DataFrame(dict(condition=condition, shared_frames=h,
            source=source, offset=qstart, alarm=alarm2,
            true_hit=((adjusted >= 2) & truth).any(1), located=correct,
            wrong_alarm=mismatches.any(1), wrong_winner=winner & ~correct,
            top_tie=alarm2 & ~winner, wrong_rows=mismatches.sum(1))))
        true_votes = np.zeros(len(q), int)
        witness = np.zeros(len(q), int)
        if h:
            assert truth[np.arange(len(q)), rows].all()
            true_votes = count[np.arange(len(q)), rows]
            # Do matching extrema actually occur among the physically shared published frames?
            for k, row in enumerate(rows):
                first = max(qstart[k], start[row])
                shared = frames[rec[row]][first:first+h].astype(np.float32)
                lo = (x32[row, 26:39] == query[k, 26:39]) & (shared.min(0) == query[k, 26:39])
                hi = (x32[row, 39:52] == query[k, 39:52]) & (shared.max(0) == query[k, 39:52])
                witness[k] = (lo | hi).sum()
            assert np.all(witness <= true_votes)
        for cutoff in (1, 2, 3, 4):
            alarm = high >= cutoff
            wrong = (count >= cutoff) & ~truth
            right = (true_votes == high) & unique & alarm
            bad = alarm & unique & ~right
            ambiguous = alarm & ~unique
            assert np.array_equal(right.astype(int)+bad+ambiguous, alarm.astype(int))
            checked.append(pd.DataFrame(dict(
                condition=condition, h=h, threshold=cutoff, source=source, offset=qstart,
                alarm=alarm, true_hit=true_votes >= cutoff, located=right, wrong_alarm=wrong.any(1),
                wrong_winner=bad, top_tie=ambiguous, wrong_rows=wrong.sum(1),
                wrong_candidates=len(train)-int(h > 0), exact52=exact, observed=witness >= cutoff,
                changed_alarms=alarm != (original_count.max(axis=1) >= cutoff),
                changed_pairs=(count != original_count).sum(1))))
    return checked, false, supplement, dict(rotation=rotation, partition=part, training_rows=len(train),
                         training_recordings=len(np.unique(rec)), distinct_audio52=len(known32),
                         queries_per_condition=len(anchors), target_motion_windows=int(seen.sum()))


def summarize_posthoc(supplement):
    report = []
    for condition, q in pd.concat(supplement, ignore_index=True).groupby("condition", sort=False):
        h = q.shared_frames.iloc[0]
        unique = q.groupby(["source", "offset"]).alarm
        assert len(q) == 1854 and q.shared_frames.nunique() == 1
        assert q.alarm.sum() == q.located.sum() + q.wrong_winner.sum() + q.top_tie.sum()
        report.append(dict(condition=condition, shared_frames=h, threshold=2, queries=len(q),
            distinct_blocks=unique.ngroups, blocks_ever_flagged=unique.max().sum(),
            alarms=q.alarm.sum(), alarm_pct=100*q.alarm.mean(),
            true_hits=q.true_hit.sum() if h else np.nan, located=q.located.sum() if h else np.nan,
            located_pct=100*q.located.mean() if h else np.nan, wrong_alarms=q.wrong_alarm.sum(),
            wrong_winners=q.wrong_winner.sum(), top_ties=q.top_tie.sum(), wrong_rows=q.wrong_rows.sum()))
    return pd.DataFrame(report)


def run(cache):
    data = read_old(cache)
    results, inventory, false, supplement = [], [], [], []
    for r, p in np.ndindex(3, 2):
        batch, collisions, alternate, stats = check_bank(*data, r, p)
        results.extend(batch)
        false.extend(collisions)
        supplement.extend(alternate)
        inventory.append(stats)
        print("Checked training bank", r, p, flush=True)
    all_rows = pd.concat(results, ignore_index=True)
    report = []
    for (t, condition), rows in all_rows.groupby(["threshold", "condition"], sort=False):
        n = len(rows)
        assert n == 1854
        per_audio = rows.groupby(["source", "offset"]).alarm
        h = int(rows.h.iloc[0])
        row = dict(condition=condition, shared_frames=h, threshold=t, queries=n,
                   distinct_blocks=per_audio.ngroups, blocks_ever_flagged=per_audio.max().sum(),
                   alarms=rows.alarm.sum(), alarm_pct=100*rows.alarm.mean(),
                   true_hits=rows.true_hit.sum() if h else np.nan,
                   located=rows.located.sum() if h else np.nan,
                   located_pct=100*rows.located.mean() if h else np.nan,
                   shared_extrema_hits=rows.observed.sum() if h else np.nan,
                   wrong_alarms=rows.wrong_alarm.sum(), wrong_winners=rows.wrong_winner.sum(),
                   top_ties=rows.top_tie.sum(), wrong_rows=rows.wrong_rows.sum(),
                   wrong_candidates=rows.wrong_candidates.sum(), exact52=rows.exact52.sum(),
                   alarms_changed_by_float32=rows.changed_alarms.sum(),
                   pairs_with_vote_change_float32=rows.changed_pairs.sum())
        report.append(row)
    table = pd.DataFrame(report)
    primary = table[table.threshold == 2]
    assert len(primary) == len(CONDITIONS)
    audit = pd.DataFrame(false).groupby("condition", sort=False).sum().reset_index()
    np.testing.assert_array_equal(audit.wrong_pairs, primary.wrong_rows)
    alternate = summarize_posthoc(supplement)
    np.testing.assert_array_equal(alternate.condition, primary.condition)
    assert np.all(alternate.alarms.to_numpy() <= primary.alarms.to_numpy())
    for name, frame in (("extrema_primary", primary), ("extrema_thresholds", table),
                        ("extrema_false_sources", audit),
                        ("extrema_singleton_posthoc", alternate),
                        ("training_banks", pd.DataFrame(inventory))):
        path = HERE / (name + ".csv")
        if path.exists():
            previous = pd.read_csv(path)
            pd.testing.assert_frame_equal(frame[previous.columns].reset_index(drop=True), previous,
                                          check_dtype=False, rtol=1e-8, atol=1e-8)
        frame.to_csv(path, index=False, float_format="%.9g")
    print(alternate.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("cache", type=Path, help="Directory containing the old attoumi_sample.csv")
    with threadpool_limits(limits=1):
        run(cli.parse_args().cache)
