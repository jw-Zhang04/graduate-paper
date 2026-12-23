"""Paired GPU fits. Use the archived teacher targets and the original student stream."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from targets import targets, np, pd
from allocation import ce, torch, steps, streams, solve, SEEDS, FOLDS, appearances
from fit_allocation import setup, batches
from fit import Student, predict
from correction.train import aicos
from strength.support import PANEL, cells
from factorial.complete import complete

HERE = Path(__file__).resolve().parent
TREE = ("MOT", "WISDM", "KU", "AICOS")
PANELS = (*TREE, "strong", "deep")


def soft_ce(tag, z, i, y, w, q):
    cost = torch.nn.functional.cross_entropy(z, q[tag][i], reduction="none")
    return (w[i] * cost).sum() / w[i].sum(), None


def monitor(t, held, x, test, mid, end):
    # Unaugmented windows for both endpoints. Do not select checkpoints on held-out scores.
    net = Student("motion", t.y.nunique()).cuda()
    both = torch.cat((x.cuda(), test[: len(held)]))
    stats = {}
    for when, state in (("mid", mid), ("end", end)):
        net.load_state_dict(state)
        y = predict(net, both).argmax(1)
        for split, df, pred in (("fit", t, y[: len(t)]), ("held", held, y[len(t) :])):
            rates = pd.Series(pred == df.y.values).groupby(df.person.values).mean()
            stats[f"{split}_{when}"] = 100 * rates.mean()
    return stats


def train(panel, source, tmp):
    started = perf_counter()
    special = panel == "AICOS"
    ds = "AICOS" if special else PANEL[panel]
    scores, log = {}, []
    for h, t, held, x, test in aicos(tmp) if special else batches(ds):
        assert set(t.person).isdisjoint(held.person)
        n = 600 if special else steps(ds, h)
        k = t.y.nunique()
        weights = ce.weights(t.person.values, t.y.values, k)
        for seed in SEEDS:
            stem = f"fold{h}_{seed}"
            saved = tmp / "paired" if special else HERE.parent / "factorial/results" / panel / "original"
            with np.load(saved / (stem + ".npz")) as old:
                if special:
                    ids, e, p = old["ids"], old["q_E"], old["q_PG"]
                else:
                    ids, e, p = source.pop((panel, h, seed))
                schedule = streams(x, h, seed, n, k)
                np.testing.assert_array_equal(schedule[1][0].cpu().numpy().ravel(), ids)
                frame, g, design = appearances(t, ids)
                w = weights[ids].reshape(n, -1)
                batch = (w / w.sum(1, keepdims=True)).ravel()
                pi, q, stats = targets(e, frame, design, batch)
                original = dict(P=p, PI=pi)
                if special:
                    corners, _ = complete(frame, g, design, e, p)
                    original.update(I=corners["I"], G=corners["G"])
                if panel not in TREE:
                    del q["LS10"]  # Identical student stream to the corresponding tree experiment.
                check = h == 0 and seed == SEEDS[0]
                args = x, t, test, h, seed, n
                _, z0, _, audit = solve(*args, original, check, presentations=schedule)
                np.testing.assert_array_equal(z0.pop("P"), old["PG" if special else "P"])
            mid = {}
            end, z, _, audit2 = solve(
                *args, q, check, presentations=schedule, criterion=soft_ce, midpoint=mid
            )
            for name, vals in {**z0, **z}.items():
                scores[stem + "_" + name] = vals[: len(held)]
            diag = monitor(t, held, x, test, mid["P2"], end["P2"])
            log.append(
                dict(
                    panel=panel,
                    h=h,
                    seed=seed,
                    steps=n,
                    replayed=True,
                    eager=audit.get("matches_eager", False) and audit2.get("matches_eager", False),
                    **stats,
                    **diag,
                )
            )
        print(panel, "fold", h, "seconds", round(perf_counter() - started, 1), flush=True)
    assert len(log) == 24 and sum(row["eager"] for row in log) == 1
    np.savez_compressed(HERE / (panel + ".npz"), **scores)
    return log


if __name__ == "__main__":
    setup()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    with TemporaryDirectory() as temp, torch.cuda.stream(torch.cuda.Stream()):
        keys = {(p, h, s) for p in PANELS if p != "AICOS" for h in FOLDS for s in SEEDS}
        source = {(p, h, s): (ids, e, q) for p, h, s, ids, e, q in cells(keys)}
        assert set(source) == keys
        rows = []
        for panel in PANELS:
            rows.extend(train(panel, source, Path(temp)))
            pd.DataFrame(rows).to_csv(HERE / "training.csv", index=False)
    torch.cuda.synchronize()
