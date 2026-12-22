"""MotionSense V-R, 23 held-out people. Change only the offline reference, on CPU."""
from observe import DIR, DEST, FIELDS, combine, deviation, each, offset
from allocation import OUT, VIEWS, FOLDS, SEEDS, np, pd, torch, ce, inputs
from train_pairs import Student
from score_assignment import INDEX, describe
from scipy.special import softmax

ROOTS = {"original": OUT / "MOT", "regrouped": DEST / "MOT"}
METRICS = "B_score B_unit D_top D_unit F1 positive expected_positive excess".split()


@torch.inference_mode()
def ce_offsets(h, trial, x, query):
    net = Student("motion", 6).eval()
    dev, errors = {}, {}
    for s in SEEDS:
        key = VIEWS / "MOT" / f"fold{h}_{s}"
        net.load_state_dict(torch.load(key.with_suffix(".pt"), map_location="cpu", weights_only=True)["CE"])
        with np.load(key.with_suffix(".npz")) as saved:
            z = net(query).numpy()
            np.testing.assert_array_equal(z.argmax(1), saved["CE"].argmax(1))
            errors[s] = abs(z - saved["CE"]).max()
            assert errors[s] < 2e-5
        p = softmax(net(x).numpy().astype(float) / 2, axis=1)
        dev[s] = deviation(trial, p, 6)
    return dev, errors


def cosine(x, y):
    return (x*y).sum() / (np.linalg.norm(x) * np.linalg.norm(y))


def compare():
    d, raw, _, test, _, ref = inputs("MOT")
    x = torch.from_numpy(ce.worker_args(d.assign(**{"eval": False}), raw, {})[0])
    use = (d.view != "other") & (d.person != 1)
    assert use.sum() == 3070 and (test.person != 1).sum() == 10269
    assert set(d.trial[use]).isdisjoint(test.trial)
    rows, cells, directions = [], [], {}
    with np.load(DIR / "MOT.npz") as archive:
        for h in FOLDS:
            trial = d[(d.fold == h) & (d.view != "other")]
            held = test[test.fold == h]
            tree = {v: offset(trial, archive, v, h, True, 6, exclude=1) for v in ROOTS}
            trial = trial[trial.person != 1]
            hard, errors = ce_offsets(h, trial, x[trial.index.to_numpy()], x[ref[held.index]])
            keep = (held.person != 1).to_numpy()
            held = held[keep].reset_index(drop=True)
            assert set(trial.person) == set(held.person)
            for s in SEEDS:
                key = f"fold{h}_{s}"
                b = {v: combine(tree[v], pd.read_csv(path / (key + ".csv"))) for v, path in ROOTS.items()}
                # Exclude the paired initialization and average offsets, not probabilities.
                hard_ref = np.mean([a for seed, a in hard.items() if seed != s], axis=0)
                directions[key] = hard_ref
                a, c = b["original"], b["regrouped"]
                cells.append([h, s, len(a), errors[s], cosine(a, c), cosine(a, hard_ref), cosine(c, hard_ref)])
                for v, path in ROOTS.items():
                    with np.load(path / (key + ".npz")) as fits:
                        rs = [arm for arm in fits if arm.startswith("R")]
                        assert len(rs) == 6
                        z = {arm: fits[arm][keep] for arm in ["V", *rs]}
                    refs = {"matched": b[v], "swapped": b["regrouped" if v == "original" else "original"],
                            "CE": hard_ref}
                    for name, dev in refs.items():
                        np.testing.assert_allclose(dev.sum(0), 0, atol=1e-10)
                        null = (dev > 0).mean(0)
                        rms = np.sqrt((dev**2).sum(2).mean())
                        for i, (u, ix) in enumerate(held.groupby("person").indices.items()):
                            vals = each(held.y.to_numpy()[ix], {arm: p[ix] for arm, p in z.items()},
                                        "V", rs, dev[i], null)
                            rows.append([v, name, h, u, s, rms, *vals])
    scores = pd.DataFrame(rows, columns=["version", "reference", *INDEX, "rms", *FIELDS])
    scores["B_unit"] = scores.B_score / scores.rms
    scores["D_unit"] = scores.D_top / scores.rms
    audit = pd.DataFrame(cells, columns="h seed people CE_max_error trees_cos original_CE_cos regrouped_CE_cos".split())
    np.savez(DIR / "control_refs.npz", **directions)
    return scores, audit


def summarize(scores):
    assert len(scores) == 2 * 3 * 23 * 6 and scores.person.nunique() == 23
    np.testing.assert_allclose(scores.F1, scores.positive + scores.other, atol=1e-10)
    np.testing.assert_allclose(scores.excess, scores.positive - scores.expected_positive, atol=1e-10)
    info = []
    for version, group in [*scores.groupby("version"), ("mean", scores)]:
        # Pair the two scoring designs on the same person and seed before resampling.
        parts = {name: sub.groupby(INDEX)[METRICS].mean() for name, sub in group.groupby("reference")}
        for name in ["swapped", "CE"]:
            diff = parts["matched"] - parts[name]
            np.testing.assert_allclose(diff.F1, 0, atol=1e-10)
            parts["matched-" + name] = diff
        for name, part in parts.items():
            for key in METRICS:
                info.append(describe(part[key], version=version, reference=name, metric=key))
    return pd.DataFrame(info)


if __name__ == "__main__":
    torch.set_num_threads(1)
    scores, audit = compare()
    summary = summarize(scores)
    assert not torch.cuda.is_initialized()
    scores.to_csv(DIR / "control.csv", index=False)
    audit.to_csv(DIR / "control_cells.csv", index=False)
    summary.to_csv(DIR / "control_summary.csv", index=False)
    print(summary.pivot(index=["version", "reference"], columns="metric", values="mean").to_string())
