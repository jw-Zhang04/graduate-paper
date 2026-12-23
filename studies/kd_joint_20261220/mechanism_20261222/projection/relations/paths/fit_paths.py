"""Re-fit native students, replay independent heads on each post-dropout stream, and probe the final CNN."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

HERE = Path(__file__).resolve().parent
R = HERE.parent
sys.path.insert(0, str(R))
from panel_records import save_panel
from sources import (
    base,
    batches,
    teachers,
    labels,
    appearances,
    ce,
    data,
    streams,
    solve,
    scores,
    transformed,
    teacher_parts,
    projected,
    torch,
    total,
    SEEDS,
    P,
    PAIR,
)
from fit import predict


def probe(features, query, train, k):
    # One label-only readout rule for every final frozen encoder. No test statistics.
    w = ce.weights(train.person.values, train.y.values, k)
    w = w / w.sum()
    mu = w @ features
    scale = np.sqrt(w @ np.square(features - mu).sum(1))
    x = np.ascontiguousarray(np.c_[(features - mu) / scale, np.ones(len(features))])
    t = np.c_[(query - mu) / scale, np.ones(len(query))]
    q = 0.9 * np.eye(k)[train.y.values] + 0.1 / k

    def objective(flat):
        W = flat.reshape(-1, k)
        z = x @ W
        cost = w @ (logsumexp(z, axis=1) - (z * q).sum(1)) + 0.0005 * (flat @ flat)
        grad = x.T @ (w[:, None] * (softmax(z, axis=1) - q)) + 0.001 * W
        return cost, grad.ravel()

    res = minimize(
        objective,
        np.zeros(x.shape[1] * k),
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1e-14, gtol=1e-10, maxiter=300, maxcor=18),
    )
    err = np.linalg.norm(res.jac)
    assert err < 1e-7, (res.message, err)
    return (t @ res.x.reshape(-1, k)).astype("float32"), err


def replay(sched, train, targets, inputs, states, queries, *, heads=None):
    init, (batch, _, _, rates), _ = sched
    head = deepcopy(init.head).cuda()
    lr = rates[0].clone()
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.01, capturable=True, fused=True)
    start = {k: v.cuda() for k, v in init.head.state_dict().items()}
    w = torch.tensor(
        ce.weights(train.person.values, train.y.values, head.out_features), device="cuda", dtype=torch.float32
    )[batch.flatten()]
    # All arms read the exact same contiguous presentation indices and loss weights as solve().
    ids = torch.arange(w.numel(), device="cuda").reshape_as(batch)
    ix = ids[0].clone()
    q = torch.from_numpy(targets["P"]).cuda()
    x = next(iter(inputs.values()))[0].clone()

    def update():
        opt.zero_grad(set_to_none=True)
        loss = base.soft_ce("G2", head(x), ix, None, w, {"G2": q})[0]
        loss.backward()
        opt.step()

    for _ in range(3):
        update()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        update()
    result = {}
    for backbone, features in inputs.items():
        for name, y in targets.items():
            if (
                backbone != "P"
                and name != "P"
                and (backbone.startswith("X") or name.startswith("X"))
                and name != backbone
            ):
                continue
            head.load_state_dict(start)
            for state in opt.state.values():
                for v in state.values():
                    v.zero_()
            q.copy_(torch.from_numpy(y))
            for j in range(len(batch)):
                x.copy_(features[j])
                lr.copy_(rates[j])
                ix.copy_(ids[j])
                graph.replay()
            assert all(st["step"].item() == len(batch) for st in opt.state.values())
            if name == backbone:
                for key, val in head.state_dict().items():
                    assert torch.equal(val.cpu(), states[backbone]["head." + key]), (backbone, key)
            result[backbone + "_" + name] = predict(head, queries[backbone])
            if heads is not None:
                heads[backbone + "_" + name] = {k: v.detach().cpu().numpy().copy() for k, v in head.named_parameters()}
    return result


def cell(ds, h, seed, t, held, x, test, raw, models, source):
    n = 600 if ds == "AICOS" else base.steps(ds, h)
    k = t.y.nunique()
    sched = streams(x, h, seed, n, k)
    ids, e = source
    np.testing.assert_array_equal(ids, sched[1][0].cpu().numpy().ravel())
    frame, g, _ = appearances(t, ids)
    y = frame.y.values
    w = ce.weights(t.person.values, t.y.values, k)[ids].reshape(n, -1)
    w = (w / w.sum(1, keepdims=True)).ravel()
    swapped, p2, stats = labels(e, frame, w, seed, h)
    static = y >= k - 2
    targets = {"P": p2.astype("float32")}
    for j, a in enumerate(swapped.values(), 1):
        targets["X" + str(j)] = np.where(static[:, None], a, targets["P"])
    if ds == "KU":
        _, six, _ = transformed(raw, h, seed, sched)
        feats = ce.train.teacher_features(six)
        if seed == SEEDS[0]:
            np.testing.assert_array_equal(scores(models, feats, frame, 64), e)
        three = scores(models, feats, frame, 32)
        b = projected(teacher_parts(three, frame), frame, w)[0].astype("float32")
        targets["B"] = b
        targets["U"] = np.where((y == 3)[:, None], targets["P"], b)
        targets["R"] = np.where((y == 3)[:, None], b, targets["P"])
    ls = 0.9 * np.eye(k)[y] + 0.1 / k
    inputs, mid = {}, {}
    first = h == 0 and seed == SEEDS[0]
    states, native, _, checks = solve(
        x,
        t,
        test,
        h,
        seed,
        n,
        targets,
        first,
        presentations=sched,
        criterion=base.soft_ce,
        midpoint=mid,
        head_inputs=inputs,
    )
    rows = []
    queries = {}
    saved = {}
    net = base.Student("motion", k).cuda()
    for a, q in targets.items():
        err = abs(total(q - ls, g, w) / np.bincount(g, w)[:, None]).max()
        assert err < 1e-7 and q.min() > 0 and q[np.arange(len(y)), y].min() >= 0.5
        diag = base.monitor(t, held, x, test, mid[a], states[a])
        net.conv.load_state_dict({key[5:]: v for key, v in states[a].items() if key.startswith("conv.")})
        net.head = torch.nn.Identity()
        # Keep the native 512-row chunks for exact replay, including the AICOS training tail.
        queries[a] = torch.from_numpy(predict(net, test)).cuda()
        z, grad = probe(predict(net, x.cuda()), predict(net, test[: len(held)]), t, k)
        saved[a + "_probe"] = z
        rows.append(
            dict(
                panel=ds,
                h=h,
                seed=seed,
                arm=a,
                n=n,
                mean_error=err,
                probe_grad=grad,
                eager=bool(checks.get("matches_eager", False) and a == "P"),
                **diag,
            )
        )
    z = replay(sched, t, targets, inputs, states, queries)
    for a in targets:
        np.testing.assert_array_equal(z[a + "_" + a], native[a])
    return {**saved, **{key: v[: len(held)] for key, v in z.items()}}, rows


def run(ds):
    started = perf_counter()
    src = {} if ds == "AICOS" else data(ds)
    out, logs = {}, []
    with TemporaryDirectory() as tmp, np.load(P / f"{ds}.npz") as main:
        for h, t, held, x, test, raw in batches(ds, Path(tmp)):
            assert set(t.person).isdisjoint(held.person)
            models = teachers(t, raw, h) if ds == "KU" else None
            for seed in SEEDS:
                stem = f"fold{h}_{seed}_"
                if ds == "AICOS":
                    with np.load(Path(tmp) / "paired" / f"fold{h}_{seed}.npz") as f:
                        source = f["ids"], f["q_E"]
                else:
                    source = src.pop((ds, h, seed))
                z, log = cell(ds, h, seed, t, held, x, test, raw, models, source)
                np.testing.assert_array_equal(z.pop("P_P"), main[stem + "P2"])
                if ds == "KU":
                    with np.load(PAIR / "sensors/KU.npz") as f, np.load(R / "sources/KU.npz") as aux:
                        np.testing.assert_array_equal(z.pop("B_B"), f[stem + "orig"])
                        for a, num in [("U", 1), ("R", 6)]:
                            np.testing.assert_array_equal(z.pop(a + "_" + a), aux[stem + f"orig_{num}"])
                if ds == "MOT":
                    with np.load(R / "sources/MOT_refined.npz") as f:
                        for j in (1, 2, 3):
                            np.testing.assert_array_equal(z[f"X{j}_X{j}"].argmax(1), f[stem + f"swap{j}_7"])
                out.update({stem + a: b for a, b in z.items()})
                logs.extend(log)
                if seed == SEEDS[0]:
                    print(
                        ds,
                        h,
                        "self-head & reference replay OK",
                        len(z),
                        "outputs",
                        round(perf_counter() - started, 1),
                        flush=True,
                    )
    assert not src and sum(a["eager"] for a in logs) == 1
    np.savez_compressed(HERE / f"{ds}.npz", **out)
    save_panel(HERE / "training.csv", pd.DataFrame(logs))
    print(ds, "finished", len(logs), round(perf_counter() - started, 1), flush=True)


if __name__ == "__main__":
    base.setup()
    print(torch.__version__, torch.cuda.get_device_name())
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in sys.argv[1:] or ["KU", "MOT", "WISDM", "AICOS"]:
            assert ds in base.TREE
            run(ds)
    torch.cuda.synchronize()
