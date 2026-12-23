"""Paired CUDA students. Only new predictions are saved. Existing P2 logits must replay."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
from joint import compare

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]
from projection import train as base
from targets import SOFT, teacher_parts, projected
from allocation import torch, ce, streams, solve, SEEDS, FOLDS, appearances


def labels(e, frame, w, seed, h):
    p2, _, ls, _ = projected(teacher_parts(e, frame), frame, w)
    q, stats = compare(e, frame, w, p2, ls, SOFT)
    return q, p2, stats


def fit_panel(panel, source, temp, previous, dest, build):
    start = perf_counter()
    special = panel == "AICOS"
    ds = "AICOS" if special else base.PANEL[panel]
    outputs, log = {}, []
    with np.load(HERE.parent / (panel + ".npz")) as saved:
        for h, t, held, x, test in base.aicos(temp) if special else base.batches(ds):
            assert set(t.person).isdisjoint(held.person)
            n = 600 if special else base.steps(ds, h)
            k = t.y.nunique()
            weights = ce.weights(t.person.values, t.y.values, k)
            for seed in SEEDS:
                key = panel, h, seed
                stem = f"fold{h}_{seed}"
                if special:
                    with np.load(temp / "paired" / (stem + ".npz")) as old:
                        ids, e = old["ids"], old["q_E"]
                else:
                    ids, e = source.pop(key)
                schedule = streams(x, h, seed, n, k)
                np.testing.assert_array_equal(schedule[1][0].cpu().numpy().ravel(), ids)
                frame, _, _ = appearances(t, ids)
                w = weights[ids].reshape(n, -1)
                w = (w / w.sum(1, keepdims=True)).ravel()
                q, p2, stats = build(e, frame, w, seed, h)
                np.testing.assert_allclose(stats["rms_to_ls"], previous.loc[key, "p2_vs_ls"],
                                           atol=1e-9, rtol=0)
                first = next(iter(q))
                q["P2"] = p2.astype("float32")
                mid = {}
                end, pred, _, checks = solve(
                    x, t, test, h, seed, n, q, h == 0 and seed == SEEDS[0],
                    presentations=schedule, criterion=base.soft_ce, midpoint=mid)
                np.testing.assert_array_equal(pred.pop("P2")[:len(held)], saved[stem + "_P2"])
                for name, value in pred.items():
                    outputs[stem + "_" + name] = value[:len(held)]
                diag = base.monitor(t, held, x, test, mid[first], end[first])
                log.append(dict(panel=panel, h=h, seed=seed, steps=n, replayed=True,
                                eager=checks.get("matches_eager", False),
                                grad_error=checks.get("relative_grad_error"), **stats, **diag))
            print(panel, "fold", h, "seconds", round(perf_counter() - start, 1), flush=True)
    assert len(log) == 24
    np.savez_compressed(dest / (panel + ".npz"), **outputs)
    return log


def run(dest, build):
    base.setup()
    previous = pd.read_csv(HERE.parent / "training.csv").set_index(["panel", "h", "seed"])
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with TemporaryDirectory() as temp, torch.cuda.stream(torch.cuda.Stream()):
        keys = {(p, h, s) for p in base.PANELS if p != "AICOS" for h in FOLDS for s in SEEDS}
        source = {(p, h, s): (ids, e) for p, h, s, ids, e, _ in base.cells(keys)}
        assert set(source) == keys
        rows = []
        for panel in base.PANELS:
            rows.extend(fit_panel(panel, source, Path(temp), previous, dest, build))
            pd.DataFrame(rows).to_csv(dest / "training.csv", index=False)
        assert not source and len(rows) == 144
    torch.cuda.synchronize()


if __name__ == "__main__":
    run(HERE, labels)
