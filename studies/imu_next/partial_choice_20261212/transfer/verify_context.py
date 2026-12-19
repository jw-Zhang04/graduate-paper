"""Rebuild the context permutation and refit the two endpoint seeds, single-threaded."""
import argparse
from pathlib import Path

# Independent replay helpers set thread limits before loading numerical libraries.
from verify import HERE, SEEDS, model, read_inputs, windows
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

ACTIONS = ("Cycling", "Lying", "Running", "Sitting", "Standing", "Walking")
METHODS = ("common_g", "native", "no_lat", "motion", "audio")


def reconstruct(dev, test):
    """Use label text and original recording positions, without reading saved predictions."""
    class_names = sorted(set(dev.label))
    action = np.array([ACTIONS.index(label.split(" + ")[0]) for label in class_names])
    blocks, labels = {}, {}
    for i, (person, text) in enumerate(zip(dev.person, dev.label)):
        main, context = text.split(" + ")
        blocks.setdefault((person, main), []).append(i)
        labels.setdefault((person, main), set()).add(context)
    eligible = sorted(pair for pair, values in labels.items() if len(values) > 1)
    positions = [blocks[pair] for pair in eligible]
    assert len(eligible) == 45 and len({p for p, _ in eligible}) == 29
    assert sum(map(len, positions)) == 315
    assert all(len(blocks[key]) == 3*len(labels[key]) for key in blocks)
    people = set(dev.person)
    tag = []
    for person, text in zip(test.person, test.label):
        main, context = text.split(" + ")
        options = labels.get((person, main), set())
        if person not in people:
            tag.append("outside")
        elif context in options:
            tag.append("multi" if len(options) > 1 else "single")
        else:
            tag.append("new_context" if options else "new_family")
    tag = np.array(tag)
    counts = {"multi": (27, 180), "single": (41, 164), "new_context": (21, 34),
              "new_family": (17, 34), "outside": (4, 7)}
    for name, (n, size) in counts.items():
        group = test.loc[tag == name]
        assert len(group) == size and group.person.nunique() == n
    np.testing.assert_array_equal(tag == "outside", test.status == "new_person")
    np.testing.assert_array_equal(np.isin(tag, ["multi","single"]), test.status == "seen")
    primary = test.loc[tag == "multi"]
    paired = primary.groupby([primary.person, primary.label.str.partition(" + ")[0]]).class_id.transform("nunique") > 1
    assert paired.sum() == 142 and primary.loc[paired, "person"].nunique() == 18

    # Shuffle source row IDs. Verify both the exact recording permutation and the class histogram.
    rng = np.random.default_rng(121208)
    source = np.tile(np.arange(len(dev)), (len(SEEDS), 1))
    for row in source:
        for block in positions:
            order = np.array(block)
            rng.shuffle(order)
            row[block] = order
    y, person, fold = (dev[key].to_numpy() for key in ("class_id", "person", "fold"))
    perm = y[source]
    for v in (person, fold, action[y]):
        assert np.all(v[source] == v)
    fixed = np.ones(len(dev), bool)
    fixed[np.concatenate(positions)] = False
    assert np.all(source[:, fixed] == np.where(fixed)[0])
    for panel in range(-1, 5):
        keep = np.flatnonzero(fold != panel)
        assert np.all(np.sort(source[:, keep], axis=1) == keep)
        if panel >= 0:
            assert set(person[keep]).isdisjoint(test.loc[test.fold == panel, "person"])
        counts_before = np.sort(person[keep] * 15 + y[keep])
        assert np.all(np.sort(person[keep] * 15 + perm[:, keep], axis=1) == counts_before)
    changed = (perm != y).sum(1)
    print("Reconstructed", len(perm), "plans. Changed labels (min, mean, max):",
          changed.min(), changed.mean(), changed.max(), flush=True)
    return action, tag, perm


def columns(matrices):
    # Each independent replay matrix contains one row per original, natural window.
    g, raw = matrices["common_g"], matrices["native"]
    np.testing.assert_array_equal(g[:, 66:], raw[:, 66:])
    return {"common_g": g, "native": raw, "no_lat": g[:, :-1],
            "motion": g[:, :66], "audio": raw[:, 66:-1]}


def replay(cache):
    dev, test, train_features, test_features, _ = read_inputs(cache)
    family, tag, perm = reconstruct(dev, test)
    with np.load(HERE / "context.npz") as src:
        for key, expected in [("seeds", SEEDS), ("branches", METHODS), ("record", test.record),
                              ("family", family), ("tag", tag), ("permutation", perm)]:
            np.testing.assert_array_equal(src[key], expected)
        pred, training = src["pred"], src["training"]
    assert pred.shape == (2, 40, 5, 419, 3) and training.shape == (6, 40, 5)
    assert pred.min() >= 0 and pred.max() < 15 and np.isfinite(training).all()
    x, q = columns(train_features), columns(test_features)
    rows = []
    # Fold 1 has one absent class. Its fixed 15-class F1 tests the zero-division convention.
    for panel in (-1, 1):
        use = dev.index[dev.fold != panel].to_numpy()
        target = test.index.to_numpy() if panel < 0 else test.index[test.fold == panel].to_numpy()
        common = set(dev.person.iloc[use]) & set(test.person.iloc[target])
        if panel == 1:
            assert not common and set(range(15)) - set(dev.class_id.iloc[use]) == {10}
        train_rows, test_rows = windows(use), windows(target)
        primary = target[tag[target] == "multi"]
        for k in (0, len(SEEDS)-1):
            y = perm[k, train_rows // 3]
            changes = int((perm[k, use] != dev.class_id.to_numpy()[use]).sum())
            for j, method in enumerate(METHODS):
                inputs = x[method][train_rows]
                fit = model(SEEDS[k]).fit(inputs, y)
                found = fit.predict(q[method][test_rows])
                expected = pred[int(panel >= 0), k, j][target].ravel()
                np.testing.assert_array_equal(found, expected)
                score = 100*f1_score(y, fit.predict(inputs), labels=range(15), average="macro", zero_division=0)
                error = abs(score - training[panel+1, k, j])
                assert error < 1e-10
                rows.append(dict(panel=panel, seed=SEEDS[k], method=method, features=inputs.shape[1],
                                 train_records=len(use), train_classes=len(fit.classes_), changed_labels=changes,
                                 overlap_people=len(common), windows=len(found), multi_windows=3*len(primary),
                                 multi_people=test.person.iloc[primary].nunique(),
                                 mismatches=int((found != expected).sum()),
                                 training_macro_f1=score, training_f1_error=error))
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "verification_context.csv", index=False, float_format="%.12g")
    print("Replayed", len(table), "fits,", table.windows.sum(), "window predictions,",
          table.mismatches.sum(), "mismatches. Max training F1 error", table.training_f1_error.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    with threadpool_limits(limits=1):
        replay(parser.parse_args().cache)
