"""Separate the effect of dropping an evaluation fold from also refitting without its people."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd

from design import FOLDS, METHODS, MODES, SEEDS, VIEWS, meta, save
from fit import key
from select_model import scores, best


def read(panel, idx):
    with np.load(key("roles", panel)) as f:
        np.testing.assert_array_equal(f["idx"], idx)
        np.testing.assert_array_equal(f["seeds"], SEEDS)
        return f["pred"]


def result(x, m):
    # x = direction, mode, unit, seed, view
    means = x[:,m].mean(axis=(0,2))
    g = means[0]-means[1]
    a, b = g[3]-g[0], g[8]-g[5]
    order = [1, 2, 0]
    chosen = {VIEWS[k]: METHODS[order[best(means[order,k])]] for k in (0,3,5,8)}
    return dict(G0=g[0], G83=g[3], delta_A=a, delta_B=b, excess=a-b, **chosen)


def main():
    dev = meta("dev")
    full = read(-1, np.arange(len(dev)))
    table = []
    for f in FOLDS:
        idx = np.flatnonzero(dev.fold != f)
        pop = dev.iloc[idx]
        assert not set(pop.person).intersection(dev.loc[dev.fold == f,"person"])
        y = pop.class_id.to_numpy()
        restricted = scores(y, np.take(full,idx,axis=-2))
        refitted = scores(y,read(f,idx))
        for m, mode in enumerate(MODES):
            original, reduced = result(restricted,m), result(refitted,m)
            table.append(dict(panel=f, mode=mode, people=pop.person.nunique(),
                              classes=pop.class_id.nunique(), recordings=len(pop),
                              **{"restricted_"+k:v for k,v in original.items()},
                              **{"refitted_"+k:v for k,v in reduced.items()},
                              extra_shift=reduced["excess"]-original["excess"]))
    save(pd.DataFrame(table),"refit_sensitivity.csv")


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("cache",type=Path)
    parser.add_argument("--balanced",action="store_true")
    parser.parse_args()
    main()
