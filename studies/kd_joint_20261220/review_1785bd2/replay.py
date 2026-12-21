"""Reproduce the high-weight arm locally and isolate the scoring-fold component."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"motion_kd/capacity"))
from score_width import data, score, ce, KEY
from train_width import run, load


@torch.inference_mode()
def check_inference(d, raw, archive, steps):
    # Cloud materializes three contiguous axes and evaluates only held-out rows in batches of 512.
    a = raw[:, :, :3].copy()
    x = (a/np.sqrt((a*a).mean((1, 2), keepdims=True))).transpose(0, 2, 1).copy()
    original = ce.worker_args(d.assign(**{"eval": False}), raw, {})[0]
    np.testing.assert_array_equal(x, original)
    for h, (step,) in steps.items():
        test = torch.from_numpy(x[d.fold.to_numpy() == h])
        for seed in ce.SEEDS:
            folder = archive/f"fold{h}_{seed}"
            with np.load(folder/"predictions.npz") as old:
                for arm in ("CE", "H50", "E50", "H25", "E25"):
                    net, _ = load(folder/f"base_{arm}_{step}.pt")
                    pred = torch.cat([net(t) for t in test.split(512)]).argmax(1).numpy()
                    np.testing.assert_array_equal(pred, old["common_base_"+arm])


def project(e, target, train):
    # Within a person/action all training weights coincide. Restore the column
    # proportions of H or G, keeping each row's actual non-target mass.
    p = e.copy()
    for (_, y), part in train.groupby(["person", "y"]):
        ix = np.ix_(part.index, np.arange(e.shape[1]) != y)
        a = e[ix].copy()
        mass = a.sum(1)
        columns = target[ix].sum(0)
        columns *= mass.sum()/columns.sum()
        for _ in range(2000):
            a *= columns/a.sum(0)
            a *= (mass/a.sum(1))[:, None]
            if abs(a.sum(0)-columns).max() < 1e-11*len(a):
                break
        else:
            raise ArithmeticError("Non-convergent column scaling")
        delta = np.log(a/e[ix])
        assert abs(delta-delta.mean(0)-delta.mean(1)[:, None]+delta.mean()).max() < 1e-7
        p[ix] = a
    return p


def targets(train, e, h):
    e, h = e.astype(float), h.astype(float)
    idx = np.arange(len(train)), train.y.to_numpy()
    w = 1/train.groupby(["person", "y"]).person.transform("size").to_numpy()

    def pool(*keys):
        group = train.groupby([*keys, "y"]).ngroup().to_numpy()
        sums = np.zeros((group.max()+1, e.shape[1]))
        np.add.at(sums, group, e*w[:, None])
        q = sums[group]
        q[idx] = 0
        q *= ((1-e[idx])/q.sum(1))[:, None]
        q[idx] = e[idx]
        sums.fill(0)
        np.add.at(sums, group, (q-e)*w[:, None])
        assert abs(sums).max() < 2e-6
        return q

    np.testing.assert_allclose(h, pool(), atol=2e-7, rtol=0)
    g = pool("fold")
    q = dict(H=h, E=e, C=(h+e)/2, G=g, U=pool("person"),
             P=project(e, h, train), Q=project(e, g.astype("float32").astype(float), train))
    if "trial" in train:
        q["R"] = pool("person", "trial")
    for name, values in q.items():
        np.testing.assert_array_equal(values[idx], e[idx])
        np.testing.assert_allclose(values.sum(1), 1, atol=2e-7, rtol=0)
        assert values.min() > 0
        q[name] = values.astype("float32")
    for name, base in [("P", "H"), ("Q", "G")]:
        for _, part in train.groupby(["person", "y"]):
            delta = q[name][part.index].astype(float)-q[base][part.index]
            assert abs(delta.mean(0)).max() < 2e-7
    return q


def replay(ds, work):
    d, raw, archive, source = data(ds)
    steps = {t.fold: (t.common,) for t in pd.read_csv(archive/"steps.csv").itertuples()}
    check_inference(d, raw, archive, steps)
    hints = {}
    with np.load(source/"targets.npz") as saved:
        for fold in steps:
            rows = d[d.fold != fold].reset_index(drop=True)
            q = targets(rows, saved[f"E{fold}"], saved[f"H{fold}"])
            hints.update({f"{a}{fold}": v for a, v in q.items()})
    arms = ("CE",) + tuple(a+"50" for a in q)
    run(ds, d, raw, hints, steps, 600, work, widths=("base",), arms=arms)
    inputs = ce.worker_args(d.assign(**{"eval": False}), raw, {})
    jobs = [(ds, d, work, source, h, {"common": t}, "layers", {"base": arms})
            for h, (t,) in steps.items()]
    with ProcessPoolExecutor(4, initializer=ce.init_workers, initargs=inputs) as workers:
        tables, _ = zip(*workers.map(score, jobs))
    scores = pd.DataFrame(sum(tables, []), columns=KEY+"step n F1 NLL acc KL binary residual agreement excess".split())
    assert not scores.duplicated(KEY).any()
    assert scores.groupby(["view","fold","person"]).size().eq(len(arms)*len(ce.SEEDS)).all()
    decisions = {}
    for h in steps:
        for seed in ce.SEEDS:
            tag = f"fold{h}_{seed}"
            with np.load(work/tag/"layers.npz") as new, np.load(archive/tag/"predictions.npz") as old:
                for a in arms:
                    values = new["common_base_"+a]
                    if a in ("CE", "H50", "E50"):
                        np.testing.assert_array_equal(values, old["common_base_"+a])
                    else:
                        decisions[f"{tag}_{a}"] = values
    np.savez_compressed(HERE/f"{ds}_predictions.npz", **decisions)
    scores.drop(columns=["excess", "stop", "width"]).to_csv(HERE/f"{ds}_scores.csv.gz", index=False)
    print(ds, "verified all archived CE/H/E decisions", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for name in ("MOT", "WISDM"):
        with TemporaryDirectory(dir=HERE) as tmp:
            replay(name, Path(tmp))
