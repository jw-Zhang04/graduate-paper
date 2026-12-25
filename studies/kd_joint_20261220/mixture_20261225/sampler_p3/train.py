"""Add the missing P3 student to the original equal and walk80 sampled streams."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent))
from sample_fit import (CONDITIONS, HERE, PLAN, SEEDS, base, ce, draws, fit, inputs,
                        np, pd, present, projected, teacher_parts, teachers, torch)


def prepare(t, raw, pool, h, seed, epochs, case, baseline):
    ids, audit = draws(t, PLAN[case], h, seed, epochs)
    stream = present(raw, epochs, h, seed, True, draws=ids)
    np.testing.assert_array_equal(stream[1], ids)
    steps = len(stream[2])
    audit.update(h=h, seed=seed, steps=steps, case=case)
    j = CONDITIONS.index(case)
    for key, value in audit.items():
        np.testing.assert_equal(baseline["audit_"+key][j], value)

    frame = t.iloc[ids].reset_index(drop=True)
    e = np.full((len(ids), 5), np.nan)

    def predict(group):
        (ds, v), ix = group
        return ix, ce.train.soften(pool[ds, v, 3].predict_proba(x[ix]).astype("float32"))

    with ThreadPoolExecutor(4) as workers:
        x = np.concatenate(list(workers.map(ce.train.teacher_features, np.array_split(stream[-1], 24))))[:, :32]
        for ix, prob in workers.map(predict, frame.groupby(["ds", "h"]).indices.items()):
            e[ix] = prob
    fr = pd.DataFrame(dict(person=frame.groupby(["ds", "person"]).ngroup(), y=frame.action))
    w = np.full(len(ids), steps/len(ids))
    q, _, ls, err = projected(teacher_parts(e, fr), fr, w)
    q, ls = q.astype("float32"), ls.astype("float32")
    # Check the actual FP32 objectives after repetition and omission, across all six passes.
    g = fr.groupby(["person", "y"]).ngroup().to_numpy()
    gap = max(abs(np.bincount(g, diff)/np.bincount(g)).max() for diff in (q.astype(float)-ls).T)
    assert gap < 1e-7 and err < 1e-7
    audit.update(epochs=epochs, groups=g.max()+1, gap=gap, err=err)
    objectives = {"P3": (q, w)}
    if (h, seed) == (0, SEEDS[0]):
        objectives["LS10"] = (ls, w)
    return stream, objectives, audit


def run(seeds, check):
    tic = perf_counter()
    cache = HERE/"_local_windows.npz"
    table, raw, ev, query = inputs(cache if cache.exists() else None)
    budget = pd.read_csv(HERE/"budget.csv").set_index("h")
    features = ce.train.teacher_features(raw)
    out = OUT/"runs"
    if not check:
        out.mkdir(exist_ok=True)
    for h in range(4):
        keep, held = table.h != h, ev.h == h
        t = table[keep].reset_index(drop=True)
        assert set(zip(t.ds, t.person)).isdisjoint(zip(ev.ds[held], ev.person[held]))
        epochs = int(budget.loc[h, "epochs"])
        pool = None
        for seed in seeds:
            name = f"f{h}_{seed}.npz"
            path, weights = out/name, (out/name).with_suffix(".pt")
            if not check and path.exists() and weights.exists():
                continue
            if pool is None:
                pool = teachers(t, features[keep])
            preds, states, stats = {}, {}, []
            with np.load(HERE/"sampling"/name) as baseline:
                np.testing.assert_array_equal(baseline["index"], np.flatnonzero(held))
                for case in CONDITIONS:
                    stream, objectives, audit = prepare(t, raw[keep], pool, h, seed, epochs, case, baseline)
                    if check:
                        np.testing.assert_array_equal(stream[1], draws(t, PLAN[case], h, seed, epochs)[0])
                        print("CPU check", audit, flush=True)
                        assert not torch.cuda.is_initialized()
                        return
                    current = {}
                    z, logs = fit(stream, query[held.to_numpy()].cuda(), objectives,
                                  verify="LS10" in objectives, states=current)
                    if "LS10" in objectives:
                        np.testing.assert_array_equal(z["LS10"], baseline[case+"_LS10"])
                    audit.update(replay_ls="LS10" in objectives, **logs["P3"])
                    stats.append(audit)
                    preds[case+"_P3"] = z["P3"]
                    preds[case+"_ids"] = stream[1].astype("int32")
                    states[case+"_P3"] = current["P3"]
                    del stream
                    print(h, seed, case, round(perf_counter()-tic, 1), "s", flush=True)
            torch.save(states, weights)
            with path.with_suffix(".tmp").open("wb") as fp:
                np.savez_compressed(fp, index=np.flatnonzero(held), **preds,
                                    **{"audit_"+k: v.to_numpy(dtype=str if k=="case" else None)
                                       for k, v in pd.DataFrame(stats).items()})
            path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    args = parser.parse_args()
    if args.check:
        torch.set_num_threads(1)
        run([SEEDS[0]], True)
    else:
        base.setup()
        with torch.cuda.stream(torch.cuda.Stream()):
            run(args.seeds, False)
