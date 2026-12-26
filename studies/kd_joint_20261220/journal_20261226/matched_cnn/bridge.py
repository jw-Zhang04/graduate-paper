"""Post-hoc crossed controls for the existing matched teachers, body view only."""
import matched as m
from matched import np, pd, torch


def shift_recording(d, x, ev, seed):
    # Trial numbers uniquely identify the recording within subject in MotionSense.
    perm = np.arange(len(d))
    rng = np.random.default_rng([1226, seed])
    for ix in d.groupby(["person", "trial"]).indices.values():
        ix = ix[d.start.values[ix].argsort()]
        assert np.all(np.diff(d.start.values[ix]) >= x.shape[1]) and len(ix) >= 3
        lo = (len(ix)+3)//4
        perm[ix] = np.roll(ix, rng.integers(lo, len(ix)-lo+1))
    assert np.all(perm != np.arange(len(d)))
    np.testing.assert_array_equal(np.sort(perm), np.arange(len(d)))
    np.testing.assert_array_equal(np.sort(perm[ev]), np.sort(ev))
    np.testing.assert_array_equal(d[["person", "trial"]].values[perm], d[["person", "trial"]].values)
    return np.concatenate([x[:, :, :3], x[perm, :, 3:]], 2)


def complete(d, x, variants, ev, h, seed, teachers, runners, dest, ref):
    tag = f"{seed}_{h}"
    tr = d.fold.values != h
    ix = ev[~tr[ev]]
    train = d[tr].reset_index(drop=True)
    held = d.iloc[ix].reset_index(drop=True)
    assert set(train.person).isdisjoint(held.person)
    original = m.Stream(train, x[tr], h, seed)
    eval_x = (held, *original.evaluation(x[ix]))
    q, scores, _ = m.supervision(original, eval_x, x[ix], h, teachers, None)
    with np.load(ref/f"test_{tag}.npz", allow_pickle=False) as old:
        for key in ("person", "y", "row"):
            np.testing.assert_array_equal(old[key], held[key])
        for key in ("Tcnn3", "Tcnn6"):
            np.testing.assert_array_equal(old[key], scores[key])
    curves, output, signals = [], {}, []
    wrong = scores["oofcnn3"].argmax(1)
    fix = np.flatnonzero((wrong != original.y) & (scores["oofcnn6"].argmax(1) == original.y))
    for axis in ("3", "6"):
        q["soft"+axis] = scores["oofcnn"+axis].astype("f")
        q["mix"+axis] = (.5*original.one + .5*scores["oofcnn"+axis]).astype("f")
    for mode in ("soft", "mix", "global", "cnn"):
        for axis in ("3", "6"):
            t = q[mode+axis]
            diff = t[fix, original.y[fix]] - t[fix, wrong[fix]]
            signals.append(dict(mode=mode, teacher=axis, wrong_mass=np.average(
                1-t[np.arange(len(t)), original.y], weights=original.w),
                rescue_margin=np.average(diff, weights=original.w[fix])))
    for label, raw in variants.items():
        if label in ("s3", "s6"):
            stream = original
        else:
            stream = m.Stream(train, raw[tr], h, seed)
            assert original.frame.equals(stream.frame)
            assert torch.equal(original.mask, stream.mask)
            assert torch.equal(original.x[:, :5], stream.x[:, :5])
            assert torch.equal(original.z[:, 0], stream.z[:, 0])
        runner = runners[3 if label == "s3" else 6]
        train_x = (train, *stream.evaluation(raw[tr]))
        test_x = (held, *stream.evaluation(raw[ix]))
        if label == "s3":
            targets = ("mix3", "mix6")
        elif label == "shift":
            targets = ("ls", "soft3", "soft6")
        else:
            targets = ("mix3", "mix6", "global3", "global6", "cnn3", "cnn6")
        for key in targets:
            name = label+"_"+key
            logits = runner.fit(stream, q[key], train_x, test_x, curves, name)
            assert np.isfinite(logits).all()
            output[name] = logits
        del stream
    pd.DataFrame(curves).to_csv(dest/f"curves_{tag}.csv", index=False)
    pd.DataFrame(signals).to_csv(dest/f"signal_{tag}.csv", index=False)
    path = dest/f"test_{tag}.npz"
    tmp = path.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **output, person=held.person, y=held.y, row=held.row)
    tmp.replace(path)
    print("done", dest.name, tag, flush=True)


def run(ds):
    dest = m.CACHE / (ds+"_cross")
    dest.mkdir(exist_ok=True, parents=True)
    ref = m.CACHE / (ds+"_body")
    d, x, ev = m.dataset(ds, "body")
    acc = x[:, :, :3]
    diff = np.diff(acc, axis=1, prepend=acc[:, :1])
    variants = {"s3": x, "s6": x, "sd": np.concatenate([acc, diff], 2)}
    runners = {a: m.Runner(a, x.shape[1]) for a in (3, 6)}
    for seed in m.SEEDS:
        need = [h for h in m.FOLDS if not (dest/f"test_{seed}_{h}.npz").exists()]
        if not need:
            continue
        if ds == "MOT":
            variants["shift"] = shift_recording(d, x, ev, seed)
        teachers = m.teacher_pairs(d, x, ev, seed, runners, dest)
        for h in need:
            complete(d, x, variants, ev, h, seed, teachers, runners, dest, ref)


if __name__ == "__main__":
    parser = m.argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("UCI", "MOT"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.dataset)
