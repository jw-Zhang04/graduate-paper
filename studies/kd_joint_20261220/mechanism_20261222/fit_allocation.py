"""Whole-trajectory comparisons. No evaluation metrics are selected during fitting."""
from time import perf_counter
import json
import sys
from allocation import (FOLDS, SEEDS, PANELS, VIEWS, OUT, ce, np, torch, inputs, steps,
                        streams, solve, appearances, allocate)


def batches(panel):
    d, x, _, test, ev, _ = inputs(PANELS[panel])

    def normalize(table, signal):
        return torch.from_numpy(ce.worker_args(table.assign(**{"eval": False}), signal, {})[0])

    acc, evaluation = normalize(d, x), normalize(test, ev)
    for h in FOLDS:
        train = d[d.fold != h].reset_index(drop=True)
        held = test[test.fold == h].reset_index(drop=True)
        assert set(train.person).isdisjoint(held.person)
        yield h, train, held, acc[d.fold.to_numpy() != h], evaluation[test.fold.to_numpy() == h].cuda()


def train_all(panel):
    dest = OUT / panel
    dest.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    machine = dict(gpu=torch.cuda.get_device_name(), torch=torch.__version__, cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version())
    print(panel, machine, flush=True)
    for h, train, held, x, test in batches(panel):
        n = steps(PANELS[panel], h)
        for seed in SEEDS:
            key = dest / f"fold{h}_{seed}"
            marker = key.with_suffix(".json")
            old = VIEWS / panel / key.name
            info = json.loads(old.with_suffix(".json").read_text())
            assert (info["panel"], info["h"], info["seed"], info["step"]) == (panel, h, seed, n)
            assert set(info["train_people"]) == set(train.person) and set(info["test_people"]) == set(held.person)
            if marker.exists():
                rec = json.loads(marker.read_text())
                assert rec["replayed"] and all(key.with_suffix(ext).is_file() for ext in (".csv", ".npz", ".pt"))
                continue
            schedule = streams(x, h, seed, n, train.y.nunique())
            with np.load(old.with_suffix(".npz")) as f:
                ids = f["ids"]
                np.testing.assert_array_equal(schedule[1][0].cpu().numpy().ravel(), ids)
                t, g, w = appearances(train, ids)
                q, scales, err = allocate(t, g, w, f["q_syncE"], f["q_syncPG"], h, seed)
                check = h == 0 and seed == SEEDS[0]
                states, z, seen, diag = solve(x, train, test, h, seed, n, q, check, presentations=schedule)
                for a, b in (("P", "syncPG"), ("E", "syncE")):
                    np.testing.assert_array_equal(z[a], f[b])
                    np.testing.assert_array_equal(seen[a], f["train_" + b])
            new = [name for name in q if name not in ("P", "E")]
            scales.to_csv(key.with_suffix(".csv"), index=False)
            torch.save({a: states[a] for a in new}, key.with_suffix(".pt"))
            np.savez(key.with_suffix(".npz"), **{a: z[a] for a in new},
                     **{"train_" + a: seen[a] for a in new}, **{"q_" + a: q[a] for a in new})
            marker.write_text(json.dumps(dict(panel=panel, h=h, seed=seed, step=n, new=new,
                                    column_error=err, replayed=True, **machine, **diag), indent=2) + "\n")
            print(panel, h, seed, len(new), "elapsed", round(perf_counter()-start, 1), flush=True)


def setup():
    assert torch.cuda.is_available()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


if __name__ == "__main__":
    setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for panel in sys.argv[1:] or PANELS:
            train_all(panel)
    torch.cuda.synchronize()
