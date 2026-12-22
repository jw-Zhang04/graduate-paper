"""Train three paired arms on AICOS only. No test scores or model selection in this entry point."""
from pathlib import Path
from time import perf_counter
import json
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "reviewer_20261222" / "views"))
from train_pairs import (FOLDS, SEEDS, Student, ce, np, pd, projection,
                         solve, streams, torch, transformed)
from fit import predict
from aicos import ACT, OUT

K = len(ACT)
N = 600
MODELS = OUT / "paired"


def inputs():
    d, test = (pd.read_csv(OUT / (key + ".csv")) for key in ("train", "evaluation"))
    with np.load(OUT / "signals.npz") as arrays:
        six, acc = arrays["six"], arrays["acc"]
    pd.testing.assert_frame_equal(test[test.paired].reset_index(drop=True), d)
    np.testing.assert_array_equal(d.paired_row, np.arange(len(d)))
    np.testing.assert_array_equal(six[:, :, :3], acc[test.paired])
    assert d.groupby("person").fold.nunique().eq(1).all()
    assert d.groupby("person").y.nunique().eq(K).all()
    assert test.groupby("person").fold.first().equals(d.groupby("person").fold.first())
    return d, test, six, acc


def people(frame):
    return sorted(map(int, frame.person.unique()))


def forests(h, d, six):
    models, ledger, predictions = {}, [], {}
    outer = d.fold == h
    for v in FOLDS:
        if v == h:
            continue
        fit = ~d.fold.isin([h, v])
        reference = d[fit]
        assert set(reference.person).isdisjoint(d.person[~fit])
        clf = ce.train.ExtraTreesClassifier(n_estimators=128, min_samples_leaf=5, criterion="entropy",
                                             max_features="sqrt", class_weight="balanced", random_state=7201)
        clf.fit(ce.train.teacher_features(six[fit]), reference.y.to_numpy())
        np.testing.assert_array_equal(clf.classes_, np.arange(K))
        models[v] = clf
        ledger.append(dict(h=h, v=v, train=" ".join(map(str, people(reference))), n=len(reference),
                           score=" ".join(map(str, people(d[d.fold == v]))), n_score=int((d.fold == v).sum()),
                           outer=" ".join(map(str, people(d[outer])))))
        # Offline teacher diagnostic only, on paired windows of the untouched outer users.
        predictions[f"h{h}v{v}"] = clf.predict_proba(ce.train.teacher_features(six[outer]))
    return models, ledger, predictions


def labels(t, six, h, s, schedule, models):
    ids, augmented, error = transformed(six, h, s, schedule)
    count = np.bincount(ids, minlength=len(t))
    assert len(ids) == N * 96 and count.min() > 0
    seen = t.iloc[ids].reset_index(drop=True)
    full = np.full((len(ids), K), np.nan, dtype="float32")
    for v, g in seen.groupby("fold"):
        assert v != h
        p = models[v].predict_proba(ce.train.teacher_features(augmented[g.index]))
        full[g.index] = ce.train.soften(p.astype("float32"))
    assert np.isfinite(full).all() and full.min() > 0
    np.testing.assert_allclose(full.sum(1, dtype=float), 1, atol=2e-7, rtol=0)
    w = ce.weights(t.person.to_numpy(), t.y.to_numpy(), K)
    pg, gap = projection(seen, full, (w / count)[ids])
    return dict(E=full, PG=pg), ids, dict(view_error=error, column_error=gap,
                                        min_visits=int(count.min()), max_visits=int(count.max()))


def train():
    d, test, six, acc = inputs()
    data = ce.worker_args(test.assign(**{"eval": False}), acc, {})[0]
    x = torch.from_numpy(data)
    paired = x[test.paired.to_numpy()]
    assert tuple(SEEDS) == (9101, 9102, 9103, 9201, 9202, 9203)
    print("GPU", torch.cuda.get_device_name(), torch.__version__, torch.version.cuda, len(d), len(test), flush=True)
    MODELS.mkdir(exist_ok=True)
    teachers, records = {}, []
    start = perf_counter()
    for h in FOLDS:
        train_mask = d.fold != h
        t, hold = d[train_mask].reset_index(drop=True), test[test.fold == h]
        assert set(t.person).isdisjoint(hold.person) and set(t.person) | set(hold.person) == set(d.person)
        ref = paired[train_mask.to_numpy()]
        query = torch.cat((x[hold.index.to_numpy()], ref)).cuda()
        models, ledger, prob = forests(h, d, six)
        records.extend(ledger)
        teachers.update(prob)
        for s in SEEDS:
            path = MODELS / f"fold{h}_{s}"
            flag = path.with_suffix(".json")
            if flag.exists():
                prior = json.loads(flag.read_text())
                assert (prior["h"], prior["seed"], prior["step"]) == (h, s, N)
                assert prior["train"] == people(t) and prior["held"] == people(hold)
                assert all(path.with_suffix(ext).is_file() for ext in (".pt", ".npz"))
                continue
            schedule = streams(ref, h, s, N, K)
            target, ids, audit = labels(t, six[train_mask], h, s, schedule, models)
            check = h == 0 and s == SEEDS[0]
            mid, final, outputs, checks = {}, {}, {"ids":ids}, {}
            for group, q in (("kd", target), ("ce", {"CE": None})):
                state, z, shown, diag = solve(ref, t, query, h, s, N, q, check,
                                              presentations=schedule, midpoint=mid)
                final.update(state)
                outputs.update(z)
                checks[group] = diag
                if group == "kd":
                    for arm in q:
                        outputs["train_" + arm] = shown[arm]
                        outputs["q_" + arm] = q[arm]
            net = Student("motion", K).cuda()
            for a in ("CE", "E", "PG"):
                for snap, j in ((mid[a], N//2), (final[a], N)):
                    assert all(int(v) == j for k, v in snap.items() if k.endswith("num_batches_tracked"))
                net.load_state_dict(mid[a])
                outputs[a + "_300"] = predict(net, query)
            torch.save({300: mid, 600: final}, path.with_suffix(".pt"))
            np.savez_compressed(path.with_suffix(".npz"), **outputs)
            info = dict(h=h, seed=s, step=N, train=people(t), held=people(hold),
                        n_fit=len(t), n_test=len(hold), torch=str(torch.__version__),
                        device=torch.cuda.get_device_name(), cuda=torch.version.cuda, **audit, **checks)
            flag.write_text(json.dumps(info, indent=2)+"\n")
            print(h, s, "s", round(perf_counter()-start, 1), audit if s == SEEDS[0] else "", flush=True)
    assert len(records) == len(teachers) == 12
    pd.DataFrame(records).to_csv(OUT / "teachers.csv", index=False)
    np.savez_compressed(OUT / "teacher_outer.npz", **teachers)


if __name__ == "__main__":
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    with torch.cuda.stream(torch.cuda.Stream()):
        train()
    torch.cuda.synchronize()
