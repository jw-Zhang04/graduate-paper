"""Independent development-only replay of 83/0 allocation. Run with the intake cache path."""
import argparse
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
DIAG = BASE / "diagnostics"
CONDITIONS = ("with_center", "without_center", "excess")
K = 15


def inputs(cache):
    with np.load(cache / BASE.name / "dev.npz") as bank:
        data = dict(bank)
    # Select only development IDs, before parsing any remaining metadata fields.
    ids = {str(i) for i in data["record"]}
    with (BASE / "records.csv").open(encoding="utf8") as stream:
        header = next(stream).strip().split(",")
        dev = pd.DataFrame([line.strip().split(",") for line in stream
                            if line.partition(",")[0] in ids], columns=header)
    assert dev.part.eq("dev").all()
    dev = dev[["record", "person", "fold", "group", "class_id"]].astype(int)
    np.testing.assert_array_equal(dev.record, data["record"])
    lookup = dict(zip(dev.record, dev.index))
    roles = pd.read_csv(BASE / "roles.csv")
    triple = np.array([[[lookup[x] for x in (r.A, r.B, r.C)]
                        for r in roles[(roles.direction == 0) & (roles["round"] == i)].itertuples()]
                       for i in range(3)])
    assert triple.shape == (3, 194, 3)
    for col in ("group", "person", "class_id"):
        info = dev[col].to_numpy()[triple]
        assert (info == info[0, :, :1]).all()
    for group in triple.transpose(1, 0, 2):
        assert len(set(group.ravel())) == 3 and len(set(map(frozenset, group[:, :2]))) == 3
    with np.load(DIAG / "allocation_predictions.npz") as z:
        for field, ref in [("ids", triple[:, :, :2]), ("methods", ["native", "common_g"]),
                           ("trees", [128, 8]), ("training", CONDITIONS[:2]),
                           ("views", [0, 83]), ("seeds", np.arange(101, 141))]:
            np.testing.assert_array_equal(z[field], ref)
        pred, distance = z["pred"], z["distance"]
    assert pred.shape == (2, 2, 2, 3, 40, 2, 194, 2, 2)
    assert 0 <= pred.min() <= pred.max() < K
    return dev, data, triple, pred, distance


def training(triplets, centers):
    rows = []
    for a, b, c in triplets:
        if centers:
            rows.extend(((a, 1), (b, 1)))
        rows.extend((c, i) for i in range(3))
    assert len(set(rows)) == (970 if centers else 582)
    return rows


def distances(bank, triple, archived):
    audio = bank["natural"].astype(float)
    result = np.empty(triple[:, :, :2].shape)
    for r, triplets in enumerate(triple):
        scale = np.std([audio[i, slot] for i, slot in training(triplets, True)], axis=0)
        scale[scale == 0] = 1.
        for g, (a, b, _) in enumerate(triplets):
            for member, idx in enumerate((a, b)):
                result[r, g, member] = np.mean([
                    np.linalg.norm((audio[idx, k] - audio[idx, 1]) / scale) / np.sqrt(52)
                    for k in (0, 2)])
    np.testing.assert_allclose(result, archived, rtol=1e-12, atol=1e-12)
    return result


def refit(dev, bank, triple, pred):
    rows = []
    # Explicit record-slot construction. Fit eight-tree models independently.
    checks = [(128, True, 0, 0, 101), (8, True, 0, 0, 101), (128, True, 1, 1, 121),
              (128, False, 1, 2, 140), (8, False, 0, 1, 120)]
    for trees, centers, unit, rotation, seed in checks:
        def vector(i, slot, high=False):
            audio = bank["shifts"][i, 3, slot//2] if high else bank["natural"][i, slot]
            return np.r_[bank["acc"][i, unit, slot], audio, bank["latitude"][i:i+1]]

        triples = triple[rotation]
        train = training(triples, centers)
        x = np.stack([vector(i, slot) for i, slot in train])
        model = ExtraTreesClassifier(n_estimators=trees, criterion="entropy", class_weight="balanced",
                                     max_features="sqrt", min_samples_leaf=1, bootstrap=False,
                                     random_state=seed, n_jobs=1)
        model.fit(x, [dev.at[i, "class_id"] for i, slot in train])
        test, expected = [], []
        src = pred[int(trees == 8), int(not centers), unit, rotation, seed-101]
        for g, (a, b, _) in enumerate(triples):
            for m, i in enumerate((a, b)):
                assert ((i, 1) in train) == centers
                for edge, slot in enumerate((0, 2)):
                    assert (i, slot) not in train
                    for high in (0, 1):
                        test.append(vector(i, slot, high))
                        expected.append(src[high, g, m, edge])
        found = model.predict(np.stack(test))
        np.testing.assert_array_equal(found, expected)
        rows.append(dict(trees=trees, centers=int(centers), unit=("native", "common_g")[unit],
                         rotation=rotation, seed=seed, training=len(train), checked=len(found),
                         mismatches=int((found != expected).sum())))
    return rows


def choose(measure):
    # 0/1 denotes the receiver of the higher position in each pair.
    tie = measure[..., 0] == measure[..., 1]
    recipient = np.argmax(measure, axis=-1)
    for rotation, group in zip(*np.where(tie)):
        recipient[rotation, group] = (rotation + group) % 2
    return recipient, tie


def vote_rule(low, split):
    # Two predictions agreeing on a class form one pair. For a fixed number
    # of ballots this ranks exactly like sum(count**2) = n + 2*agreeing_pairs.
    assigned = np.empty((3, 40, 194), np.int8)
    tied = np.empty_like(assigned, dtype=bool)
    left, right = np.triu_indices(20, 1)
    for half in (0, 1):
        source = np.where(split == half)[0]
        score = np.where(split != half)[0]
        assert len(source) == len(score) == 20 and set(source).isdisjoint(score)
        votes = low[:, :, source]  # method, round, seed, group, member, end
        counts = (votes[:, :, left] == votes[:, :, right]).sum(axis=(2, 5))
        receiver, draw = choose(counts[1] - counts[0])
        assigned[:, score] = receiver[:, None, :]
        tied[:, score] = draw[:, None, :]
    return assigned, tied


def route(pred, recipient):
    # source, unit, round, seed, position, group, member, end
    high = recipient[..., None] == np.arange(2)
    assert (high.sum(axis=-1) == 1).all()
    k = high[None, None, :, :, None, :, :, None].astype(np.intp)
    # Index one audio position per recording. Keep the same choice at both ends.
    return np.stack([np.take_along_axis(pred, index, axis=4).reshape(2, 2, 3, 40, -1)
                     for index in (k, 1-k)])


def score_once(p, y):
    # Flatten the leading model axes, then count per-class F1 directly.
    flat = p.reshape(-1, len(y))
    actual = np.bincount(y, minlength=K)
    results = np.empty((len(flat), K))
    for j, v in enumerate(flat):
        denominator = actual + np.bincount(v, minlength=K)
        correct = np.bincount(v[v == y], minlength=K)
        results[j] = 200 * correct / denominator  # all classes represented on complete data
    return results.reshape(p.shape[:-1] + (K,))


def draw_weights(dev):
    subject = dev.groupby("person").fold.first()
    rng = np.random.default_rng(2718)
    w = np.zeros((2000, len(subject)), int)
    for f in range(5):
        use = np.where(subject.to_numpy() == f)[0]
        w[:, use] = rng.multinomial(len(use), [1./len(use)] * len(use), 2000)
    return np.vstack([np.ones(len(subject)), w, 1-np.eye(len(subject))]), subject.index.to_numpy()


def resample(p, y, owner, weights):
    # Aggregate truth+prediction and correct indicator matrices by participant.
    # The matching of group order and participant blocks is checked explicitly.
    assert np.all(np.diff(owner) >= 0)
    starts = np.unique(owner, return_index=True)[1]
    eye = np.eye(K, dtype=np.int8)
    truth = eye[y][:, None, :]
    guesses = eye[p.reshape(-1, len(y)).T]
    den = np.add.reduceat(guesses + truth, starts, axis=0, dtype=np.int16)
    tp = np.add.reduceat(guesses * truth, starts, axis=0, dtype=np.int16)
    den, tp = (x.reshape(len(starts), -1).astype(float) for x in (den, tp))
    result = np.empty((len(weights), 2, 2, 2))
    for offset in range(0, len(weights), 50):
        w = weights[offset:offset+50]
        scores = (200 * (w @ tp) / np.maximum(w @ den, 1)).reshape(len(w), 2, 2, 2, 3, 40, K)
        result[offset:offset+len(w)] = scores.mean(axis=(4, 5, 6))
        if offset == 0:
            for row in (0, 17):
                for direct, stage, unit in np.ndindex(2, 2, 2):
                    v = p[direct, stage, unit, 2, 33]
                    sk = f1_score(y, v, labels=range(K), average="macro", sample_weight=w[row, owner],
                                  zero_division=0)
                    np.testing.assert_allclose(100*sk, scores[row, direct, stage, unit, 2, 33].mean(),
                                               rtol=0, atol=1e-10)
    return result


def effect(gap):
    change = gap[0] - gap[1]
    return np.stack([change[0], change[1], change[0]-change[1]])


def contrast(single):
    return effect(single[:, :, 0] - single[:, :, 1])


def distribution(d, prefix):
    return {prefix+"p025": np.quantile(d, .025), prefix+"p975": np.quantile(d, .975)}


def audit_cell(trees, rule, pred, recipient, tied, y, owner, subjects, weights):
    p = route(pred, recipient)
    points = score_once(p, y)
    mean = points.mean(axis=(3, 4, 5))
    weighted = resample(p, y, owner, weights)
    np.testing.assert_allclose(mean, weighted[0], rtol=0, atol=1e-10)
    gaps = (weighted[:, :, :, 0] - weighted[:, :, :, 1]).transpose(1, 2, 0)
    changes = effect(gaps)
    alt = route(pred, np.where(tied, 1-recipient, recipient))
    flipped = contrast(score_once(alt, y).mean(axis=(3, 4, 5)))
    accuracy = []
    for i in range(len(subjects)):
        mask = owner == i
        hits = (p[..., mask] == y[mask])
        accuracy.append(contrast(100*hits.mean(axis=(-3, -2, -1))))
    accuracy = np.asarray(accuracy)
    by_class = contrast(points.mean(axis=(3, 4)))
    by_seed = contrast(points.mean(axis=(3, 5)))
    by_round = contrast(points.mean(axis=(4, 5)))
    decisions = 582 if rule == "distance" else 1164
    ties = tied.sum() // (40 if rule == "distance" else 20)
    rows = []
    for j, name in enumerate(CONDITIONS):
        point = changes[j, 0]
        z, deleted = changes[j, 1:2001], changes[j, 2001:]
        row = dict(trees=trees, rule=rule, comparison=name, ties=int(ties), decisions=decisions,
                   change=point, opposite_ties=flipped[j], **distribution(z, ""),
                   positive_people=int((accuracy[:, j] > 1e-10).sum()),
                   negative_people=int((accuracy[:, j] < -1e-10).sum()),
                   positive_classes=int((by_class[j] > 1e-10).sum()),
                   positive_seeds=int((by_seed[j] > 1e-10).sum()),
                   min_round=by_round[j].min(), max_round=by_round[j].max(),
                   min_delete_person=deleted.min(), max_delete_person=deleted.max())
        if j < 2:
            pos, neg = gaps[:, j, 1:2001]
            absolute = weighted[:, 0, j] - weighted[:, 1, j]
            np.testing.assert_allclose(absolute[:, 0]-absolute[:, 1], changes[j], rtol=0, atol=1e-10)
            for unit, label in enumerate(("native", "g")):
                row[label+"_change"] = absolute[0, unit]
                row.update(distribution(absolute[1:2001, unit], label+"_"))
            row.update(direct=gaps[0, j, 0], reverse=gaps[1, j, 0],
                       direct_native=mean[0, j, 0], direct_g=mean[0, j, 1],
                       reverse_native=mean[1, j, 0], reverse_g=mean[1, j, 1],
                       both_drop_draws=int((absolute[1:2001] < -1e-10).all(axis=1).sum()),
                       **distribution(pos, "direct_"), **distribution(neg, "reverse_"),
                       positive_to_negative=int(((pos > 1e-10) & (neg < -1e-10)).sum()),
                       negative_to_positive=int(((pos < -1e-10) & (neg > 1e-10)).sum()),
                       draws=len(pos))
        rows.append(row)
    individual = [dict(trees=trees, rule=rule, comparison=name, person=person,
                       accuracy_change=accuracy[i, j])
                  for i, person in enumerate(subjects) for j, name in enumerate(CONDITIONS)]
    return rows, individual, changes[[0, 2], :2001]


def compare(table, name, keys):
    reference = pd.read_csv(DIAG / name).set_index(keys).sort_index()
    replay = table.set_index(keys).sort_index()
    replay = replay.loc[reference.index, reference.columns]
    np.testing.assert_allclose(replay.to_numpy(), reference.to_numpy(), rtol=0, atol=1e-7,
                               equal_nan=True)
    return dict(source=name, rows=len(reference), compared=reference.count().sum(),
                max_error=np.nanmax(np.abs(replay.to_numpy()-reference.to_numpy())))


def replay_scores(dev, bank, triples, pred, archived):
    distances_all = distances(bank, triples, archived)
    weights, people = draw_weights(dev)
    ids = triples[0, :, 0]
    y = np.repeat(dev.class_id.to_numpy()[ids], 4)
    owner = np.repeat(np.searchsorted(people, dev.person.to_numpy()[ids]), 4)
    assert np.unique(y).size == K and np.unique(owner).size == len(people) == 50
    rows, personal, sims, split_rows = [], [], [], []
    for tree_index, trees in enumerate((128, 8)):
        current = pred[tree_index]
        low = current[0, :, :, :, 0]  # the assigning models saw centers, but only low inputs queried
        half = np.arange(40) >= 20
        for policy in ("distance", "stability"):
            if policy == "distance":
                receiver, tie = [np.repeat(v[:, None], 40, axis=1) for v in choose(distances_all)]
            else:
                receiver, tie = vote_rule(low, half)
            points, subjects, paired = audit_cell(trees, policy, current, receiver, tie,
                                                   y, owner, people, weights)
            rows.extend(points)
            personal.extend(subjects)
            sims.extend(paired)
            print(trees, policy, "complete", flush=True)
        splits = [half, np.arange(40) % 2 == 1]
        splits.extend(np.random.default_rng(k).permutation(40) >= 20 for k in range(502, 552))
        for split_id, split in enumerate(splits):
            recv, ties = vote_rule(low, split)
            values = [contrast(score_once(route(current, key), y).mean(axis=(3, 4, 5)))
                      for key in (recv, np.where(ties, 1-recv, recv))]
            for j, comparison in enumerate(CONDITIONS):
                split_rows.append(dict(trees=trees, split=split_id, comparison=comparison,
                                       ties=int(ties.sum() // 20), change=values[0][j],
                                       opposite_ties=values[1][j]))
    sims = np.array(sims)
    scale = np.std(sims[:, 1:], axis=1, ddof=1)
    maximum = np.max(abs(sims[:, 1:] - sims[:, :1])/scale[:, None], axis=0)
    critical = np.percentile(maximum, 95)
    for row, err in zip((r for r in rows if r["comparison"] != "without_center"), scale, strict=True):
        row.update(sim_lo=row["change"]-critical*err, sim_hi=row["change"]+critical*err)
    table = pd.DataFrame(rows)
    key = ["trees", "rule", "comparison"]
    reports = [compare(table, "allocation.csv", key), compare(table, "allocation_endpoints.csv", key),
               compare(pd.DataFrame(personal), "allocation_people.csv", key+["person"]),
               compare(pd.DataFrame(split_rows), "allocation_splits.csv", ["trees", "split", "comparison"])]
    for file, data in [("allocation_replay.csv", table), ("allocation_agreement.csv", pd.DataFrame(reports))]:
        data.to_csv(HERE / file, index=False, float_format="%.12g")
    print(pd.DataFrame(reports).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("--scores-only", action="store_true", help="Skip refitting the five reference forests.")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        inputs_dev = inputs(args.cache)
        if not args.scores_only:
            checks = refit(*inputs_dev[:4])
            print("Independent refits:", len(checks), "All predictions matched.", flush=True)
            pd.DataFrame(checks).to_csv(HERE / "allocation_refits.csv", index=False)
        replay_scores(*inputs_dev)
