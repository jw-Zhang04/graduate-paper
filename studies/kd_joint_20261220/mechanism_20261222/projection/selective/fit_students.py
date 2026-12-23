"""Cross-fit three-axis probes on outer training data only. Fit single students on the paired streams."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]
from projection import train as prev
from targets import SMOOTH, teacher_parts, projected
from allocation import torch, ce, streams, solve, SEEDS, FOLDS, appearances
from balance import selective


def probe_scores(t, x, h, seed, views, frame, cache):
    k = t.y.nunique()
    assert h not in t.fold.values and t.groupby("person").fold.nunique().eq(1).all()
    z = np.full((len(frame), k), np.nan)
    for v in sorted(t.fold.unique()):
        a, b = sorted([int(h), int(v)])
        mask = t.fold.to_numpy() != v
        tr = t[mask].reset_index(drop=True)
        dest = frame.fold.to_numpy() == v
        assert set(tr.fold) == set(FOLDS) - {a, b}
        assert set(tr.person).isdisjoint(frame.person[dest])
        key = a, b, seed
        if key not in cache:
            ls = (1 - SMOOTH) * np.eye(k)[tr.y] + SMOOTH / k
            raw = x[mask]
            args = raw, tr, raw[:1].cuda(), 10 + 10 * a + b, seed + 10000, 600
            state, _, _, _ = solve(*args, {"LS": ls.astype("float32")}, criterion=prev.soft_ce)
            cache[key] = state["LS"], tr[["person", "y"]].copy()
        weights, records = cache[key]
        pd.testing.assert_frame_equal(records, tr[["person", "y"]])
        net = prev.Student("motion", k).cuda()
        net.load_state_dict(weights)
        z[dest] = prev.predict(net, views[torch.as_tensor(dest, device="cuda")])
    assert np.isfinite(z).all()
    return softmax(z, axis=1)


def fit_dataset(ds, panels, source, tmp, audit):
    tic = perf_counter()
    special = ds == "AICOS"
    outputs = {p: {} for p in panels}
    probes = {}
    log = []
    with np.load(HERE.parent / (ds + ".npz")) as saved:
        for h, t, held, x, test in prev.aicos(tmp) if special else prev.batches(ds):
            assert set(t.person).isdisjoint(held.person)
            n = 600 if special else prev.steps(ds, h)
            k = t.y.nunique()
            weights = ce.weights(t.person.values, t.y.values, k)
            for seed in SEEDS:
                stem = f"fold{h}_{seed}"
                schedule = streams(x, h, seed, n, k)
                ids = schedule[1][0].cpu().numpy().ravel()
                frame, g, _ = appearances(t, ids)
                w = weights[ids].reshape(n, -1)
                w = (w / w.sum(1, keepdims=True)).ravel()
                views = schedule[1][1].flatten(0, 1)
                prob = probe_scores(t, x, h, seed, views, frame, probes)
                for panel in panels:
                    if special:
                        with np.load(tmp / "paired" / (stem + ".npz")) as src:
                            expected, e = src["ids"], src["q_E"]
                    else:
                        expected, e = source.pop((panel, h, seed))
                    np.testing.assert_array_equal(ids, expected)
                    parts = teacher_parts(e, frame)
                    p2, _, smooth, _ = projected(parts, frame, w)
                    rms = np.sqrt(np.average(((p2 - smooth) ** 2).sum(1), weights=w))
                    np.testing.assert_allclose(
                        rms, audit.at[(panel, h, seed), "p2_vs_ls"], atol=1e-11, rtol=0
                    )
                    q, stats = selective(p2, smooth, prob, frame.y.to_numpy(), g, w, h, seed, panel == ds)
                    q["LS10"] = smooth.astype("float32")
                    first = h == 0 and seed == SEEDS[0]
                    mid = {}
                    end, pred, _, checks = solve(
                        x,
                        t,
                        test,
                        h,
                        seed,
                        n,
                        q,
                        first,
                        presentations=schedule,
                        criterion=prev.soft_ce,
                        midpoint=mid,
                    )
                    np.testing.assert_array_equal(pred.pop("LS10")[: len(held)], saved[stem + "_LS10"])
                    for label, values in pred.items():
                        outputs[panel][stem + "_" + label] = values[: len(held)]
                    diag = prev.monitor(t, held, x, test, mid["Select"], end["Select"])
                    ls_diag = prev.monitor(t, held, x, test, mid["LS10"], end["LS10"])
                    log.append(
                        dict(
                            panel=panel,
                            h=h,
                            seed=seed,
                            steps=n,
                            replayed=True,
                            eager=checks.get("matches_eager", False),
                            **stats,
                            **diag,
                            **{"ls_" + a: b for a, b in ls_diag.items()},
                        )
                    )
            print(
                ds, "fold", h, "probes", len(probes), "seconds", round(perf_counter() - tic, 1), flush=True
            )
    assert len(probes) == 36
    for panel, data in outputs.items():
        assert len(data) == 24 * (4 if panel == ds else 3)
        np.savez_compressed(HERE / (panel + ".npz"), **data)
    return log


if __name__ == "__main__":
    prev.setup()
    audit = pd.read_csv(HERE.parent / "training.csv").set_index(["panel", "h", "seed"])
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with TemporaryDirectory() as temp, torch.cuda.stream(torch.cuda.Stream()):
        keys = {(p, h, s) for p in prev.PANELS if p != "AICOS" for h in FOLDS for s in SEEDS}
        source = {(p, h, s): (ids, e) for p, h, s, ids, e, _ in prev.cells(keys)}
        assert set(source) == keys
        rows = []
        for ds in prev.TREE:
            panels = [p for p in prev.PANELS if prev.PANEL.get(p, p) == ds]
            rows.extend(fit_dataset(ds, panels, source, Path(temp), audit))
            pd.DataFrame(rows).to_csv(HERE / "training.csv", index=False)
        assert not source and len(rows) == 144
    torch.cuda.synchronize()
