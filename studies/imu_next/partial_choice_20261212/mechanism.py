"""Summarize the matched change in the native versus g gap and its distribution."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from design import HERE, MODES, METHODS, SEEDS, DRAWS, LEVELS, VIEWS, K, meta, save
from fit import key
from select_model import scores
from outer import BOOT, LOO


def changes(x, h, unit=0, ref=1):
    # Last dimensions are preprocessing and source. Leading dimensions may include seeds or people.
    gap = x[..., unit, :] - x[..., ref, :]
    a = gap[..., VIEWS.index("A"+str(h))] - gap[..., 0]
    b = gap[..., VIEWS.index("B"+str(h))] - gap[..., VIEWS.index("B0")]
    return np.stack([a, b, a-b], axis=-1)


def summarize():
    with np.load(HERE / "inner_by_seed.npz") as data:
        raw = data["scores"][0]  # direction, mode, preprocessing, seed, view
    seed = raw.mean(axis=0).transpose(0, 2, 1, 3)
    with np.load(HERE / "resampling.npz") as data:
        weighted = data["scores"][0].transpose(1, 0, 2, 3)
    primary = changes(weighted[0], 83)[:, [0, 2]]
    width = np.quantile(np.max(np.abs(primary[BOOT]-primary[0]), axis=1), .95)
    contrast = []
    for m, mode in enumerate(MODES):
        for u, ref in ((0, 1), (2, 1), (0, 2)):
            for h in LEVELS[1:]:
                b = changes(weighted[m], h, u, ref)
                s = changes(seed[m], h, u, ref)
                np.testing.assert_allclose(s.mean(axis=0), b[0], atol=1e-10)
                for j, name in enumerate(("A", "B", "excess")):
                    x, z = b[BOOT, j], s[:, j]
                    main = (m, u, ref, h) == (0, 0, 1, 83) and j in (0, 2)
                    contrast.append(dict(mode=mode, unit=METHODS[u], ref=METHODS[ref], h=h, contrast=name,
                                         difference=b[0, j], p025=np.quantile(x, .025), p975=np.quantile(x, .975),
                                         simultaneous_low=b[0, j]-width if main else np.nan,
                                         simultaneous_high=b[0, j]+width if main else np.nan,
                                         seed_sd=z.std(ddof=1), first20=z[:20].mean(), last20=z[20:].mean(),
                                         seeds_positive=(z > 1e-10).sum(), seeds_negative=(z < -1e-10).sum(),
                                         boot_pos=(x > 1e-10).sum(), boot_neg=(x < -1e-10).sum(),
                                         delete_min=b[LOO, j].min(), delete_max=b[LOO, j].max()))
    save(pd.DataFrame(contrast), "gap_changes.csv")


def members():
    dev = meta("dev")
    with np.load(key("roles", -1)) as data:
        p = data["pred"]
        np.testing.assert_array_equal(data["idx"], np.arange(len(dev)))
    truth = dev.class_id.to_numpy()
    # Average accuracy contributions, keeping people and classes as the unit of reporting.
    correct = 100*(p == truth[None, None, None, None, None, :, None]).mean(axis=(0, 3, 6))
    out = []
    for variable in ["person", "label", "platform"]:
        for value, idx in dev.groupby(variable).indices.items():
            mean = correct[..., idx].mean(axis=-1)
            for m, mode in enumerate(MODES):
                a, b, excess = changes(mean[m], 83)
                out.append(dict(group=variable, value=value, mode=mode,
                                platform=dev.platform.iloc[idx[0]] if variable == "person" else "",
                                people=dev.person.iloc[idx].nunique(), recordings=len(idx), targets=2*len(idx),
                                A0=mean[m, 0, 0]-mean[m, 1, 0], A83=mean[m, 0, 3]-mean[m, 1, 3],
                                A_change=a, B_change=b, excess=excess,
                                A_native=mean[m, 0, 3]-mean[m, 0, 0],
                                A_g=mean[m, 1, 3]-mean[m, 1, 0]))
    save(pd.DataFrame(out), "accuracy_changes.csv")
    # For a given direction, hold C fixed by matching B from the opposite direction.
    rows = []
    for end, sl in (("left", slice(0, 1)), ("right", slice(1, 2)), ("both", slice(0, 2))):
        s = scores(truth, p[..., sl]).mean(axis=3)
        for direction in (0, 1, -1):
            if direction == -1:
                v = s.mean(axis=0)
            else:
                v = s[direction].copy()
                v[..., 5:] = s[1-direction, ..., 5:]
            for m, mode in enumerate(MODES):
                a, b, excess = changes(v[m], 83)
                for view, values in zip(VIEWS[:-1], v[m].T):
                    rows.append(dict(end=end, A_direction=direction, mode=mode, view=view,
                                     native=values[0], common_g=values[1], rms=values[2],
                                     best=METHODS[(1, 2, 0)[np.argmax(np.round(values[[1, 2, 0]], 10))]],
                                     A_change=a, B_change=b, excess=excess))
    save(pd.DataFrame(rows), "endpoints.csv")


def agreement():
    with np.load(HERE / "inner_by_seed.npz") as data:
        base = data["scores"].mean(axis=1)
    rows = []
    for fold, block in zip([-1, 0, 1, 2, 3, 4], base):
        for m, mode in enumerate(MODES):
            for v, view in enumerate(VIEWS):
                x = block[m, :, :, v].T
                for family, units in (("all", (1, 2, 0)), ("g_rms", (1, 2))):
                    win = np.array(units)[np.argmax(np.round(x[:, units], 10), axis=1)]
                    rows.append(dict(panel=fold, mode=mode, family=family, view=view,
                                     native=(win == 0).sum(), common_g=(win == 1).sum(),
                                     rms=(win == 2).sum(), seeds=len(SEEDS)))
    save(pd.DataFrame(rows), "single_seed_choices.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.parse_args()
    summarize()
    members()
    agreement()
