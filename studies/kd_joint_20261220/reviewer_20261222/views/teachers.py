"""Score raw or augmented six-axis windows with the original cross-fitted teachers."""
import sys

from design import ROOT, PANELS, FOLDS, ce, np, torch, source
from scipy.special import softmax

sys.path.insert(0, str(ROOT / "stairs_control"))
from deep_fit import MEMBERS, TEACH, Teacher, predict


def ensemble(held, people):
    key = "".join(map(str, held))
    nets = []
    with torch.random.fork_rng(devices=[]):
        for member in MEMBERS:
            blob = torch.load(TEACH / f"held{key}_{member}.pt", map_location="cpu", weights_only=True)
            assert blob["excluded"] == held and blob["member"] == member and set(blob["people"]) == people
            net = Teacher()
            net.load_state_dict(blob["state"])
            nets.append(net.cuda())
    return nets


def scorer(panel, h, d, raw):
    """Initialize once per outer fold. evaluate(v, six) returns float32 T=2 probabilities."""
    assert panel in PANELS and h in FOLDS and raw.shape == (len(d), 100, 6)
    t = d[d.fold != h].reset_index(drop=True)
    expected = source(panel, t, h)["E"]
    deep = panel == "deep"
    if not deep:
        features = ce.train.teacher_features(raw[d.fold != h])
    models = {}
    for v in t.fold.unique():
        fit = t.fold != v
        people = set(t.person[fit])
        assert people.isdisjoint(d.person[d.fold.isin([h, v])])
        if deep:
            models[v] = ensemble(sorted([h, v]), people)
        else:
            clf = ce.train.ExtraTreesClassifier(
                n_estimators=128, min_samples_leaf=5, criterion="entropy",
                max_features="sqrt", class_weight="balanced", random_state=7201,
            )
            models[v] = clf.fit(features[fit], t.y.to_numpy()[fit])

    def evaluate(v, six):
        assert six.shape[1:] == (100, 6) and six.dtype == np.float32
        model = models[v]
        if deep:
            x = torch.from_numpy(six.transpose(0, 2, 1).copy()).cuda()
            # The archived teacher used TF32 convolutions. Restore the student's settings on exit.
            with torch.backends.cudnn.flags(enabled=True, deterministic=True, allow_tf32=True):
                p = np.mean([softmax(predict(net, x).astype(float), axis=1) for net in model], axis=0)
        else:
            p = model.predict_proba(ce.train.teacher_features(six))
        return ce.train.soften(p.astype("float32")).astype("float32")

    actual = np.empty_like(expected)
    for v in models:
        original = raw[d.fold == v]
        actual[t.fold == v] = evaluate(v, original)
        if deep:
            # Replay the archive's 512-row batches without reading any outer-fold signals.
            rows = d.fold[d.fold.isin([h, v])].to_numpy() == v
            padded = np.zeros((len(rows), 100, 6), dtype="float32")
            padded[rows] = original
            np.testing.assert_array_equal(evaluate(v, padded)[rows], expected[t.fold == v])
    evaluate.error = float(np.abs(actual - expected).max())
    assert evaluate.error <= (5e-4 if deep else 0), (panel, h, evaluate.error)
    return evaluate
