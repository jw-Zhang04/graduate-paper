"""Reproduce P and E, then fit one protected and one dose-matched student."""
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from allocation import SEEDS, FOLDS, ROOT, ce, np, pd, torch, steps, streams, solve, tables
from fit_allocation import setup, batches
from strength.support import ARCHIVE, PANEL, cells


def protect(P, E, z, y, w):
    ix = np.arange(len(y)), y
    best = z.argmax(1)
    z = z.copy()
    z[ix] = -np.inf
    rival = np.arange(len(y)), z.argmax(1)
    block = (best == y) & (E[rival] > P[rival])
    safe = np.where(block[:, None], P, E)

    def dose(q):
        return np.average(abs(q.astype(float) - P).sum(1), weights=w)

    lam = dose(safe) / dose(E)
    scale = (P.astype(float) + lam * (E.astype(float) - P)).astype(P.dtype)
    assert 0 < lam < 1 and (safe[rival][best == y] <= P[rival][best == y]).all()
    for q in [safe, scale]:
        np.testing.assert_array_equal(q[ix], P[ix])
        assert q.min() > 0 and np.max(abs(q.sum(1, dtype=float) - 1)) < 2e-7
    err = abs(dose(scale) - dose(safe))
    assert err < 2e-7
    return dict(Safe=safe, Scale=scale), dict(block=np.average(block, weights=w), scale=lam, dose_error=err)


def aicos(root):
    path = ROOT / "independent_20261222/results"
    prefix = path.relative_to(ROOT.parents[1]).as_posix()
    run(
        [
            "tar",
            "-xf",
            str(ARCHIVE / "independent_20261222.tar.zst"),
            "-C",
            root,
            "--strip-components=4",
            prefix + "/signals.npz",
            prefix + "/paired/*.npz",
        ],
        check=True,
    )
    t, test = tables("AICOS")
    pd.testing.assert_frame_equal(test[test.paired].reset_index(drop=True), t)
    with np.load(root / "signals.npz") as f:
        x = torch.from_numpy(ce.worker_args(test.assign(**{"eval": False}), f["acc"], {})[0])
    for h in FOLDS:
        tr = t.fold != h
        held = test[test.fold == h]
        raw = x[test.paired.to_numpy()][tr.to_numpy()]
        yield h, t[tr].reset_index(drop=True), held, raw, torch.cat((x[held.index.to_numpy()], raw)).cuda()


def train(panel, source, tmp):
    tic = perf_counter()
    special = panel == "AICOS"
    ds = "AICOS" if special else PANEL[panel]
    scores, checks = {}, []
    for h, t, held, x, test in aicos(tmp) if special else batches(ds):
        assert set(t.person).isdisjoint(held.person)
        n = 600 if special else steps(ds, h)
        K = t.y.nunique()
        for seed in SEEDS:
            stem = f"fold{h}_{seed}"
            saved = tmp / "paired" if special else HERE.parent / "factorial/results" / panel / "original"
            with np.load(saved / (stem + ".npz")) as old:
                if special:
                    ids, e, p = old["ids"], old["q_E"], old["q_PG"]
                    for tag, key in [("CE", "CE"), ("P", "PG"), ("E", "E")]:
                        scores[stem + "_" + tag] = old[key][: len(held)]
                else:
                    ids, e, p = source.pop((panel, h, seed))
                schedule = streams(x, h, seed, n, K)
                np.testing.assert_array_equal(schedule[1][0].cpu().numpy().ravel(), ids)
                verify = h == 0 and seed == SEEDS[0]
                args = x, t, test, h, seed, n
                _, z, shown, diag = solve(*args, dict(P=p, E=e), verify, presentations=schedule)
                np.testing.assert_array_equal(z["P"], old["PG" if special else "P"])
                np.testing.assert_array_equal(z["E"], old["E"])
            y = t.y.to_numpy()[ids]
            # The training loss normalizes within each minibatch, then each step counts once.
            w = ce.weights(t.person.to_numpy(), t.y.to_numpy(), K)[ids].reshape(n, -1)
            w = (w / w.sum(1, keepdims=True)).ravel()
            q, audit = protect(p, e, shown["P"], y, w)
            _, new, fit, diag2 = solve(*args, q, verify, presentations=schedule)
            for name in q:
                scores[stem + "_" + name] = new[name][: len(held)]
            acc = {
                name + "_train": 100 * np.average(a.argmax(1) == y, weights=w)
                for name, a in {**shown, **fit}.items()
            }
            checks.append(
                dict(
                    panel=panel,
                    h=h,
                    seed=seed,
                    steps=n,
                    replayed=True,
                    eager=diag.get("matches_eager", False) and diag2.get("matches_eager", False),
                    **audit,
                    **acc,
                )
            )
            print(panel, h, seed, round(perf_counter() - tic, 1), flush=True)
    assert len(checks) == 24 and sum(row["eager"] for row in checks) == 1
    np.savez_compressed(HERE / (panel + ".npz"), **scores)
    return checks


if __name__ == "__main__":
    setup()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        panels = sys.argv[1:] or ["MOT", "WISDM", "KU", "AICOS", "strong", "deep"]
        keys = {(p, h, s) for p in panels if p != "AICOS" for h in FOLDS for s in SEEDS}
        source = {(p, h, s): (ids, e, q) for p, h, s, ids, e, q in cells(keys)} if keys else {}
        assert set(source) == keys
        path = HERE / "training.csv"
        log = pd.read_csv(path) if path.exists() else pd.DataFrame()
        for panel in panels:
            block = pd.DataFrame(train(panel, source, Path(tmp)))
            if not log.empty:
                log = log[log.panel != panel]
            log = pd.concat([log, block], ignore_index=True)
            log.to_csv(path, index=False)
    torch.cuda.synchronize()
