"""Independent trees128 replay using development data only. Run with the intake cache root."""
import argparse
import csv
import os
from itertools import product
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import confusion_matrix, f1_score
from threadpoolctl import threadpool_limits

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
DIAG = BASE / "diagnostics"
CELLS = ("AA", "AB", "BA", "BB")
METHODS = ("native", "common_g")
LEVELS = (0, 36, 52, 83, 84)
CLASSES = np.arange(15)


def read_development(root):
    with np.load(root / BASE.name / "dev.npz") as z:
        bank = dict(z)
    wanted = set(map(str, bank["record"]))
    with (BASE / "records.csv").open(encoding="utf8") as stream:
        fields = next(csv.reader([next(stream)]))
        keep = (line for line in stream if line.partition(",")[0] in wanted)
        meta = pd.DataFrame(csv.DictReader(keep, fieldnames=fields))
    assert meta.part.eq("dev").all() and len(meta) == len(wanted) == 582
    meta = meta[["record", "person", "group", "class_id", "label"]].astype(
        {"record": int, "person": int, "group": int, "class_id": int})
    np.testing.assert_array_equal(meta.record, bank["record"])
    np.testing.assert_array_equal(bank["shifts"][:, 0], bank["natural"][:, [0, 2]])
    ids = pd.Index(meta.record)
    roster = pd.read_csv(BASE / "roles.csv")
    roles = {}
    for step, frame in roster.groupby(["direction", "round"]):
        idx = {k: ids.get_indexer(frame[k]) for k in "ABC"}
        triple = np.column_stack(list(idx.values()))
        np.testing.assert_array_equal(np.sort(triple.ravel()), np.arange(len(meta)))
        for col in ("person", "group", "class_id"):
            values = meta[col].to_numpy()[triple]
            assert (values == values[:, :1]).all()
        roles[step] = idx
    for d, side in product(range(2), "ABC"):
        used = np.concatenate([roles[d, r][side] for r in range(3)])
        np.testing.assert_array_equal(np.sort(used), np.arange(len(meta)))
    return bank, meta, roles


def class_means(values, labels):
    return np.array([values[labels == k].mean() for k in CLASSES])


def replay(bank, y, roles, pred):
    # One round from each direction, two endpoint seeds, both motion treatments.
    for (d, r), seed, (m, method) in product(((0, 0), (1, 2)), (101, 140), enumerate(METHODS)):
        idx = roles[d, r]
        rows = []
        for a, c in zip(idx["A"], idx["C"]):
            rows.extend([(a, 1), (c, 0), (c, 1), (c, 2)])
        rec, slot = np.array(rows).T
        assert len(set(rows)) == 776 and set(rec).isdisjoint(idx["B"])
        motion, lat = bank["acc"][:, m], bank["latitude"]
        train = np.column_stack([motion[rec, slot], bank["natural"][rec, slot], lat[rec]])
        model = ExtraTreesClassifier(n_estimators=128, criterion="entropy", class_weight="balanced",
                                     max_features="sqrt", min_samples_leaf=1, bootstrap=False,
                                     random_state=seed, n_jobs=1).fit(train, y[rec])
        np.testing.assert_array_equal(model.classes_, CLASSES)
        for j, cell in enumerate(CELLS):
            target, donor = idx[cell[0]], idx[cell[1]]
            truth = np.tile(y[target], 2)
            # First all left edges, then all right edges. Only the audio columns use donor IDs.
            fixed = np.vstack([motion[target, s] for s in (0, 2)])
            for hidx, h in enumerate(LEVELS):
                sound = np.vstack([bank["shifts"][donor, hidx, edge] for edge in (0, 1)])
                test = np.column_stack([fixed, sound, np.tile(lat[target], 2)])
                hard = model.predict(test)
                proba = model.predict_proba(test)
                np.testing.assert_array_equal(hard, model.classes_[proba.argmax(axis=1)])
                ref = pred[d, seed - 101, m, j, hidx][target].T.ravel()
                np.testing.assert_array_equal(hard, ref)
                yield dict(scope="refit", direction=d, round=r, seed=seed, method=method,
                           cell=cell, h=h, windows=len(hard), hard_mismatches=int((hard != ref).sum()),
                           macro_f1=100*f1_score(truth, hard, labels=CLASSES, average="macro"),
                           truth=100*class_means(proba[np.arange(len(hard)), truth], truth).mean(),
                           macro_recall=100*class_means(hard == truth, truth).mean())


def archive_scores(y, pred, sources):
    # The archive saves true-class probability averaged over directions, edges and seeds.
    # Independent probability replay above is for the sampled fits only.
    target = np.repeat(y, 2)
    metrics = {}
    for m, method in enumerate(METHODS):
        for j, cell in enumerate(CELLS):
            before = pred[:, :, m, j, 0] == y[:, None]
            for hidx, h in enumerate(LEVELS):
                p = pred[:, :, m, j, hidx]
                correct = p == y[:, None]
                f1 = []
                for guess in p.reshape(-1, len(target)):
                    cm = confusion_matrix(target, guess, labels=CLASSES)
                    f1.append(200*cm.diagonal() / (cm.sum(0) + cm.sum(1)))
                metrics[method, cell, h] = dict(
                    macro_f1=np.mean(f1, axis=0),
                    truth=class_means(sources[m, j, hidx, :, 0], y),
                    macro_recall=100*class_means(correct.mean(axis=(0, 1, 3)), y),
                    wrong_to_right=100*class_means((~before & correct).mean(axis=(0, 1, 3)), y),
                    right_to_wrong=100*class_means((before & ~correct).mean(axis=(0, 1, 3)), y))
    return metrics


def compare(metrics):
    def gap(cell, h, key):
        return metrics["native", cell, h][key] - metrics["common_g", cell, h][key]

    effects = {}
    for key in metrics["native", "AA", 0]:
        aa, ab, ba, bb = (gap(c, 83, key) - gap(c, 0, key) for c in CELLS)
        effects[key] = dict(B_motion=ba-bb, A_motion=aa-ab, interaction=(aa-ab)-(ba-bb),
                            previous_diagonal=aa-bb)
    return {name: {k: v[name] for k, v in effects.items()} for name in effects["macro_f1"]}


def summarize(metrics, contrasts_by_class):
    cells = pd.read_csv(DIAG / "crossed_cells.csv").query("mode == 'trees128'").set_index(
        ["metric", "cell", "h"])
    contrasts = pd.read_csv(DIAG / "crossed_contrasts.csv").query("mode == 'trees128'").set_index(
        ["metric", "contrast"])
    for (method, cell, h), values in metrics.items():
        scores = {k: v.mean() for k, v in values.items()}
        for k in ("macro_f1", "truth"):
            np.testing.assert_allclose(scores[k], cells.loc[(k, cell, h), method], atol=1e-7, rtol=0)
        yield dict(scope="archive", method=method, cell=cell, h=h, **scores)

    for name, values in contrasts_by_class.items():
        scores = {key: v.mean() for key, v in values.items()}
        np.testing.assert_allclose(values["macro_recall"], values["wrong_to_right"]-values["right_to_wrong"],
                                   atol=1e-10)
        for k in ("macro_f1", "truth"):
            np.testing.assert_allclose(scores[k], contrasts.loc[(k, name), "estimate"], atol=1e-7, rtol=0)
        yield dict(scope="contrast", contrast=name, **scores)


def transitions(meta, metrics, contrasts_by_class):
    # Each transition is a percentage of all paired decisions within a true class,
    # not a conditional percentage among the errors or the correct calls at h=0.
    groups = meta.groupby("class_id")
    assert groups.label.nunique().eq(1).all()
    info = [dict(scope="class", class_id=k, label=part.label.iat[0], recordings=len(part),
                 people=part.person.nunique()) for k, part in groups]
    np.testing.assert_array_equal([row["class_id"] for row in info], CLASSES)
    macro = dict(scope="macro", recordings=len(meta), people=meta.person.nunique())

    def by_class(values):
        for k, row in enumerate(info):
            yield dict(**row, **{key: v[k] for key, v in values.items()})
        yield dict(**macro, **{key: v.mean() for key, v in values.items()})

    rows, comparison = [], []
    for method, cell in product(METHODS, CELLS):
        values = {f"{name}_{h}": metrics[method, cell, h][key]
                  for h in (0, 83) for name, key in (("f1", "macro_f1"), ("truth", "truth"),
                                                     ("recall", "macro_recall"))}
        for key in ("wrong_to_right", "right_to_wrong"):
            values[key] = metrics[method, cell, 83][key]
        np.testing.assert_allclose(values["recall_83"]-values["recall_0"],
                                   values["wrong_to_right"]-values["right_to_wrong"], atol=1e-10)
        rows.extend(dict(method=method, cell=cell, **row) for row in by_class(values))
    for name, values in contrasts_by_class.items():
        series = dict(f1=values["macro_f1"], truth=values["truth"], recall=values["macro_recall"],
                      wrong_to_right=values["wrong_to_right"], right_to_wrong=values["right_to_wrong"])
        comparison.extend(dict(contrast=name, **row) for row in by_class(series))
        for level, sign in (("positive_classes", 1), ("negative_classes", -1), ("zero_classes", 0)):
            counts = {k: int((np.sign(np.where(abs(v) < 1e-10, 0, v)) == sign).sum())
                      for k, v in series.items()}
            comparison.append(dict(contrast=name, scope=level, **counts))
    return pd.DataFrame(rows), pd.DataFrame(comparison)


def main(root):
    bank, meta, roles = read_development(root)
    y = meta.class_id.to_numpy()
    with np.load(DIAG / "crossed_trees128.npz") as z:
        for key, values in (("seeds", np.arange(101, 141)), ("levels", LEVELS), ("methods", METHODS),
                            ("cells", CELLS), ("source_fields", ["truth", "center", "background", "other_people"])):
            np.testing.assert_array_equal(z[key], values)
        pred, sources = z["pred"], z["sources"]
    assert pred.shape == (2, 40, 2, 4, 5, 582, 2) and 0 <= pred.min() <= pred.max() < 15
    np.testing.assert_allclose(sources[..., 0], sources[..., 1:].sum(-1), atol=1e-9, rtol=0)
    rows = list(replay(bank, y, roles, pred))
    print("Refit predictions matched", sum(row["windows"] for row in rows))
    metrics = archive_scores(y, pred, sources)
    effects = compare(metrics)
    rows.extend(summarize(metrics, effects))
    by_cell, by_contrast = transitions(meta, metrics, effects)
    result = pd.DataFrame(rows)
    print(result[result.scope == "contrast"].dropna(axis=1).to_string(index=False))
    print(by_contrast[(by_contrast.contrast == "interaction") &
                      by_contrast.scope.str.endswith("_classes")].dropna(axis=1).to_string(index=False))
    result.to_csv(OUT / "crossed_replay.csv", index=False, float_format="%.10g")
    by_cell.to_csv(OUT / "crossed_transitions.csv", index=False, float_format="%.10g")
    by_contrast.to_csv(OUT / "crossed_transition_contrasts.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    with threadpool_limits(limits=1):
        main(parser.parse_args().cache)
