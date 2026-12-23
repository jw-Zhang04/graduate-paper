"""Apply training-only coefficients to two identically initialized linear heads, then merge."""
from collect import (
    HERE,
    P,
    SEEDS,
    PANELS,
    base,
    torch,
    batches,
    streams,
    data,
    pair,
    predict,
    np,
    pd,
    TemporaryDirectory,
    Path,
    perf_counter,
)
from risk_gate import choose, mixer, REPEAT
from panel_records import save_panel
from fit_paths import teachers, transformed, scores, ce, appearances


def merge(heads, features, operator, reference, scale_only):
    l, p = heads["L_L"], heads["L_P"]
    k = operator.shape[0]
    layer = torch.nn.Linear(features.shape[1], k).cuda()
    with torch.no_grad():
        for key, param in layer.named_parameters():
            diff = l[key] if scale_only else p[key].astype(float) - l[key]
            value = l[key] + operator @ diff
            param.copy_(torch.from_numpy(value.astype("float32")))
    z = predict(layer, torch.from_numpy(features).cuda())
    error = np.abs(z - reference).max()
    assert error < 2e-5, error
    return z, error


def run(ds, repeat):
    seeds = REPEAT if repeat else SEEDS
    name = ds + "_repeat" if repeat else ds
    start = perf_counter()
    stored = pd.read_csv(HERE / "gates.csv").query("panel == @ds").reset_index(drop=True)
    detail = pd.read_csv(HERE / "choice.csv").query("panel == @ds").reset_index(drop=True)
    # Verify selection without opening any held logits.
    for h in range(4):
        gates, log = choose(ds, h)
        pd.testing.assert_frame_equal(gates, stored[stored.h == h].reset_index(drop=True), atol=1e-9, rtol=0)
        np.testing.assert_allclose(
            detail.iloc[h, 2:].values.astype(float), list(log.values())[2:], atol=1e-10, rtol=0
        )
    audit = pd.read_csv(P / "training.csv").set_index(["panel", "h", "seed"])
    source = {} if repeat or ds == "AICOS" else data(ds)
    out, logs = {}, []
    with TemporaryDirectory() as tmp, np.load(P / f"{ds}.npz") as old:
        for h, t, held, x, test, raw in batches(ds, Path(tmp)):
            assert set(t.person).isdisjoint(held.person) and h not in set(t.fold)
            k = t.y.nunique()
            n = 600 if ds == "AICOS" else base.steps(ds, h)
            gate = stored[stored.h == h]
            selected = mixer(gate.g.to_numpy(), k)
            scaled = mixer((gate.slope * gate.scale).to_numpy(), k)
            dose = detail.loc[h, "dose"] * (np.eye(k) - np.ones((k, k)) / k)
            if repeat:
                models = teachers(t, raw, h)
            for seed in seeds:
                stem = f"fold{h}_{seed}_"
                sched = streams(x, h, seed, n, k)
                if repeat:
                    ids, six, alignment = transformed(raw, h, seed, sched)
                    frame, _, _ = appearances(t, ids)
                    e = scores(models, ce.train.teacher_features(six), frame, 64)
                    del six
                elif ds == "AICOS":
                    with np.load(Path(tmp) / "paired" / f"fold{h}_{seed}.npz") as src:
                        ids, e = src["ids"], src["q_E"]
                else:
                    ids, e = source.pop((ds, h, seed))
                np.testing.assert_array_equal(ids, sched[1][0].cpu().numpy().ravel())
                z, f, heads, features, log = pair(
                    t, x, test, h, seed, sched, e, h == 0 and seed == seeds[0], held
                )
                if repeat:
                    out[stem + "LS10"] = z[: len(held)]
                    log["alignment"] = alignment
                else:
                    np.testing.assert_array_equal(z[: len(held)], old[stem + "LS10"])
                    np.testing.assert_allclose(
                        log["rms_to_ls"], audit.loc[(ds, h, seed), "p2_vs_ls"], atol=1e-10, rtol=0
                    )
                d = f.astype(float) - z
                out[stem + "Full"] = f[: len(held)]
                for method, op in (("Guard", selected), ("Dose", dose), ("Scale", scaled)):
                    only = method == "Scale"
                    values, err = merge(heads, features, op, z + (z if only else d) @ op.T, only)
                    out[stem + method] = values[: len(held)]
                    log[method + "_merge"] = err
                logs.append(dict(panel=ds, h=h, seed=seed, **log))
            print(ds, h, "verified", round(perf_counter() - start, 1), flush=True)
    assert not source and len(out) == (60 if repeat else 96) and sum(row["eager"] for row in logs) == 1
    np.savez_compressed(HERE / f"{name}.npz", **out)
    save_panel(HERE / ("repeat_training.csv" if repeat else "training.csv"), pd.DataFrame(logs))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("panels", nargs="*")
    args = parser.parse_args()
    base.setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for ds in args.panels or PANELS:
            assert ds in PANELS
            run(ds, args.repeat)
    torch.cuda.synchronize()
