"""Use development predictions alone to choose each policy. Never read locked sensor arrays."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from design import (HERE, METHODS, MODES, SEEDS, PANELS, FOLDS, VIEWS, CANDIDATES,
                    K, meta, macro, save)
from fit import key


def read_panel(dev, panel):
    eligible = np.flatnonzero(dev.fold.to_numpy() != panel)
    subset = dev.iloc[eligible].reset_index(drop=True)
    with np.load(key("roles", panel)) as roles:
        np.testing.assert_array_equal(roles["idx"], eligible)
        np.testing.assert_array_equal(roles["seeds"], SEEDS)
        p, train = roles["pred"], roles["train"]
    assert p.shape == (2, len(MODES), 3, len(SEEDS), 10, len(eligible), 2)
    subject = np.full(p.shape[1:4] + (len(dev), 2), -1, np.int8)
    for g in FOLDS:
        if panel == g:
            continue
        pair = (g,) if panel < 0 else tuple(sorted((g, panel)))
        with np.load(key("subject", pair)) as record:
            np.testing.assert_array_equal(record["seeds"], SEEDS)
            idx = record["idx"]
            assert np.array_equal(idx, np.flatnonzero(dev.fold.isin(pair)))
            keep = dev.fold.to_numpy()[idx] == g
            subject[..., idx[keep], :] = record["pred"][..., keep, :]
    subject = subject[..., eligible, :]
    assert 0 <= subject.min() <= subject.max() < K
    d = np.broadcast_to(subject[None, :, :, :, None], p.shape[:4] + (1, len(eligible), 2))
    return subset, np.concatenate((p, d), axis=4), train


def scores(truth, pred):
    """Macro first within each permutation direction and seed, pooling its three rounds."""
    y = np.repeat(truth, pred.shape[-1])
    return np.stack([macro(y, p.reshape(*p.shape[:-2], -1)) for p in pred])


def policies():
    # Entries are ordered by the deterministic tie rule. The two joint policies
    # are the only policies allowed to choose leaf size.
    for m, mode in enumerate(MODES):
        for family, units in CANDIDATES.items():
            for v in VIEWS:
                yield f"{mode}/{family}/{v}", v, tuple((m, u) for u in units)
        for u, unit in enumerate(METHODS):
            yield f"{mode}/fixed/{unit}", None, ((m, u),)
    for v in ("B0", "D"):
        yield f"capacity/all/{v}", v, tuple((m, u) for u in CANDIDATES["all"] for m in (2, 0))


def best(values):
    # Numerical equality below 1e-10 percentage points is a tie.
    return np.argmax(np.round(values, 10), axis=-1)


def choose(panel, s):
    # s[direction, mode, unit, seed, view]
    records = []
    for name, view, valid in policies():
        base = dict(panel=panel, policy=name)
        if view is None:
            (m, u), = valid
            records.append(dict(**base, mode=MODES[m], method=METHODS[u]))
            continue
        v = VIEWS.index(view)
        x = np.stack([s[:, m, u, :, v] for m, u in valid], axis=-1)
        avg = x.mean(axis=(0, 1))
        i = best(avg)
        m, u = valid[i]
        seed_wins = best(x.mean(axis=0))
        def pick(z):
            mm, uu = valid[best(z)]
            return MODES[mm]+"/"+METHODS[uu]
        records.append(dict(**base, mode=MODES[m], method=METHODS[u], inner=avg[i],
                            margin=avg[i]-np.max(np.delete(avg, i)), single_seed_agree=(seed_wins == i).sum(),
                            first20=pick(x[:, :20].mean(axis=(0, 1))), last20=pick(x[:, 20:].mean(axis=(0, 1))),
                            forward=pick(x[0].mean(axis=0)), reverse=pick(x[1].mean(axis=0))))
    return pd.DataFrame(records)


def evaluate(dev, panel, detail=False):
    subset, p, train = read_panel(dev, panel)
    truth = subset.class_id.to_numpy()
    s = scores(truth, p)
    decisions = choose(panel, s)
    if not detail:
        return decisions
    averaged = s.mean(axis=0)
    left, right = (scores(truth, p[..., slot:slot+1]).mean(axis=0) for slot in range(2))
    detail_rows = []
    for m, u, v in np.ndindex(len(MODES), len(METHODS), len(VIEWS)):
        x = averaged[m, u, :, v]
        detail_rows.append(dict(panel=panel, mode=MODES[m], method=METHODS[u], view=VIEWS[v],
                                f1=x.mean(), seed_sd=x.std(ddof=1), first20=x[:20].mean(), last20=x[20:].mean(),
                                forward=s[0, m, u, :, v].mean(), reverse=s[1, m, u, :, v].mean(),
                                left=left[m, u, :, v].mean(), right=right[m, u, :, v].mean()))
    training_rows = [dict(panel=panel, mode=mode, method=unit,
                          role_fit=train[:, :, m, u].mean(), B0=averaged[m, u, :, VIEWS.index("B0")].mean(),
                          subject_validation=averaged[m, u, :, -1].mean())
                     for m, mode in enumerate(MODES) for u, unit in enumerate(METHODS)]
    return decisions, pd.DataFrame(detail_rows), pd.DataFrame(training_rows), s


def verify_lock():
    dev = meta("dev")
    locked = pd.read_csv(HERE / "choices.csv", keep_default_na=False)
    cols = ["panel", "policy", "mode", "method"]
    chosen = pd.concat([evaluate(dev, f) for f in PANELS], ignore_index=True)
    pd.testing.assert_frame_equal(chosen[cols], locked[cols])
    print("Recomputed all development decisions, matched", len(chosen), flush=True)


def main():
    dev = meta("dev")
    out = [evaluate(dev, f, True) for f in PANELS]
    choices, detail, train, arrays = zip(*out)
    lock = pd.concat(choices, ignore_index=True)
    target = HERE / "choices.csv"
    if target.exists():
        pd.testing.assert_frame_equal(lock, pd.read_csv(target), check_dtype=False,
                                      rtol=1e-8, atol=1e-8)
    else:
        save(lock, "choices.csv")
    save(pd.concat(detail), "inner_scores.csv")
    save(pd.concat(train), "inner_training.csv")
    np.savez_compressed(HERE / "inner_by_seed.npz", scores=np.stack(arrays), panels=PANELS,
                        modes=MODES, methods=METHODS, seeds=SEEDS, views=VIEWS)
    print("Frozen", len(lock), "choices using development data only.")
    print(lock[lock.policy.isin(["trees128/all/"+v for v in ["A0", "A83", "B0", "D"]])]
          [["panel", "policy", "method", "margin", "single_seed_agree"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("cache", type=Path, help="For CLI consistency. Selection uses no private inputs.")
    parser.parse_args()
    main()
