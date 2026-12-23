"""Select teacher residuals using cross-person AdamW updates and refit the original three-axis students."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parent)]
from projection import train as prev
from projection.selective.balance import allocate
from targets import projected, teacher_parts, SMOOTH
from allocation import torch, ce, streams, solve, SEEDS, FOLDS, appearances
from update import Update, score, STEP


def reference(t, x, h, v, seed, k, cache):
    a, b = sorted((h, int(v)))
    key = a, b, seed
    take = t.fold.to_numpy() != v
    tr = t[take].reset_index(drop=True)
    assert set(tr.fold) == set(FOLDS) - {a, b} and set(tr.person).isdisjoint(t.person[~take])
    if key not in cache:
        data = x[take]
        ls = (1 - SMOOTH) * np.eye(k)[tr.y] + SMOOTH / k
        moments = {}
        state, _, _, _ = solve(
            data,
            tr,
            data[:1].cuda(),
            10 + 10 * a + b,
            seed + 10000,
            STEP - 1,
            {"LS": ls.astype("float32")},
            criterion=prev.soft_ce,
            moments=moments,
        )
        cache[key] = (state["LS"], moments["LS"], tr[["person", "y"]])
    state, moments, identity = cache[key]
    pd.testing.assert_frame_equal(identity, tr[["person", "y"]])
    net = prev.Student("motion", k).cuda()
    net.load_state_dict(state)
    return Update(net, moments)


def query(t, x, people, k):
    ix = np.flatnonzero(t.person.isin(people))
    members = people[:, None] == t.person.to_numpy()[ix]
    labels = np.eye(k)[t.y.to_numpy()[ix]]
    assert (members @ labels > 0).all()
    return (
        x[ix].cuda(),
        torch.tensor(labels, device="cuda"),
        torch.tensor(members, dtype=torch.double, device="cuda"),
    )


def propose(run, view, weights, y, smooth, teachers, judge, other, h, seed, serial, check):
    deriv, baseline, base_score = run.start(view, weights, smooth, judge)
    u = deriv.cpu().numpy().astype(float)
    u -= u[np.arange(len(y)), y, None]
    assert np.isfinite(u).all()
    to_gpu = lambda a: torch.as_tensor(a, device=view.device, dtype=view.dtype)
    gap = run.verify(view, to_gpu(smooth), baseline) if check else 0.0
    for j, (panel, p2) in enumerate(teachers.items()):
        q, diag = allocate(p2, smooth, u, y, y, weights, h, seed + 100000 * serial, j == 0)
        choices = {}
        stats = dict(weight=weights.sum(), optimizer_error=gap, **diag)
        for name, target in q.items():
            arm = "Cross" if name == "Select" else name
            new = run.step(to_gpu(target))
            if check and arm == "Cross":
                stats["optimizer_error"] = max(gap, run.verify(view, to_gpu(target), new))
            delta = score(run.net, new, judge) - base_score
            accept = choices["Cross"][0] if arm == "Dose" else bool((delta[0] > 0) & (delta[1] >= 0))
            choices[arm] = (accept, new, target)
            stats[arm + "_accept"] = int(accept)
            stats[arm + "_soft"], stats[arm + "_hard"] = (100 * delta).tolist()
        # No audit outcome is used by any gate for this source.
        base_audit = score(run.net, baseline, other)
        picked = {}
        for arm, (accept, state, labels) in choices.items():
            diff = score(run.net, state, other) - base_audit
            stats[arm + "_audit_soft"], stats[arm + "_audit_hard"] = (100 * diff).tolist()
            picked[arm] = labels if accept else smooth
        yield panel, picked, stats


def fit_dataset(ds, panels, source, tmp, old):
    tic = perf_counter()
    special = ds == "AICOS"
    outputs = {p: {} for p in panels}
    cache = {}
    log = []
    gates = []
    for h, t, held, x, test in prev.aicos(tmp) if special else prev.batches(ds):
        assert h not in set(t.fold) and set(t.person).isdisjoint(held.person)
        assert t.groupby("person").fold.nunique().eq(1).all()
        n = 600 if special else prev.steps(ds, h)
        k = t.y.nunique()
        weights = ce.weights(t.person.values, t.y.values, k)
        for seed in SEEDS:
            stem = f"fold{h}_{seed}"
            first = h == 0 and seed == SEEDS[0]
            schedule = streams(x, h, seed, n, k)
            ids = schedule[1][0].cpu().numpy().ravel()
            frame, g, _ = appearances(t, ids)
            w = weights[ids].reshape(n, -1)
            w = (w / w.sum(1, keepdims=True)).ravel()
            views = schedule[1][1].flatten(0, 1)
            teachers = {}
            Q = {}
            for panel in panels:
                if special:
                    with np.load(tmp / "paired" / (stem + ".npz")) as src:
                        expected, e = src["ids"], src["q_E"]
                else:
                    expected, e = source.pop((panel, h, seed))
                np.testing.assert_array_equal(ids, expected)
                p2, _, smooth, _ = projected(teacher_parts(e, frame), frame, w)
                rms = np.sqrt(np.average(((p2 - smooth) ** 2).sum(1), weights=w))
                np.testing.assert_allclose(rms, old.at[(panel, h, seed), "p2_vs_ls"], atol=1e-11, rtol=0)
                teachers[panel] = p2
                arms = ["Cross", "Dose", "Shuffle"] + (["Free"] if panel == ds else [])
                Q[panel] = {a: np.full_like(smooth, np.nan, dtype="float32") for a in arms}
            serial = 0
            for v, group in t.groupby("fold"):
                run = reference(t, x, h, v, seed, k, cache)
                users = np.sort(group.person.unique())
                shift = 1 + list(SEEDS).index(seed) % (len(users) - 1)
                for person, audit in zip(users, np.roll(users, -shift)):
                    deciders = users[(users != person) & (users != audit)]
                    assert person != audit and len(deciders) >= 2
                    judge = query(t, x, deciders, k)
                    other = query(t, x, np.array([audit]), k)
                    ix = np.flatnonzero(frame.person.to_numpy() == person)
                    y = frame.y.to_numpy()[ix]
                    sub = {p: v2[ix] for p, v2 in teachers.items()}
                    args = (
                        run,
                        views[torch.as_tensor(ix, device="cuda")],
                        w[ix],
                        y,
                        smooth[ix],
                        sub,
                        judge,
                        other,
                    )
                    for panel, picked, stats in propose(*args, h, seed, serial, first and serial == 0):
                        for label, target in picked.items():
                            Q[panel][label][ix] = target
                        gates.append(
                            dict(
                                panel=panel,
                                h=h,
                                seed=seed,
                                v=v,
                                person=person,
                                audit=audit,
                                judges=len(deciders),
                                **stats,
                            )
                        )
                    serial += 1
            assert serial == t.person.nunique()
            for panel, q in Q.items():
                assert all(np.isfinite(vals).all() for vals in q.values())
                q["LS10"] = smooth.astype("float32")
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
                with np.load(HERE.parent / (ds + ".npz")) as saved:
                    np.testing.assert_array_equal(pred.pop("LS10")[: len(held)], saved[stem + "_LS10"])
                for arm, z in pred.items():
                    outputs[panel][stem + "_" + arm] = z[: len(held)]
                diag = prev.monitor(t, held, x, test, mid["Cross"], end["Cross"])
                log.append(
                    dict(
                        panel=panel,
                        h=h,
                        seed=seed,
                        steps=n,
                        replay=True,
                        eager=checks.get("matches_eager", False),
                        **diag,
                    )
                )
            if first:
                print(ds, "checked first stream", round(perf_counter() - tic, 1), flush=True)
        print(ds, "fold", h, "sec", round(perf_counter() - tic, 1), flush=True)
    assert len(cache) == 36
    for panel, arrays in outputs.items():
        assert len(arrays) == 24 * (4 if panel == ds else 3)
        np.savez_compressed(HERE / (panel + ".npz"), **arrays)
    return log, gates


if __name__ == "__main__":
    prev.setup()
    old = pd.read_csv(HERE.parent / "training.csv").set_index(["panel", "h", "seed"])
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with TemporaryDirectory() as temp, torch.cuda.stream(torch.cuda.Stream()):
        keys = {(p, h, s) for p in prev.PANELS if p != "AICOS" for h in FOLDS for s in SEEDS}
        source = {(p, h, s): (ids, e) for p, h, s, ids, e, _ in prev.cells(keys)}
        assert set(source) == keys
        rows = []
        records = []
        for ds in prev.TREE:
            panels = [p for p in prev.PANELS if prev.PANEL.get(p, p) == ds]
            log, gates = fit_dataset(ds, panels, source, Path(temp), old)
            rows.extend(log)
            records.extend(gates)
            pd.DataFrame(rows).to_csv(HERE / "training.csv", index=False)
            pd.DataFrame(records).to_csv(HERE / "updates.csv.gz", index=False)
        assert not source and len(rows) == 144
    torch.cuda.synchronize()
