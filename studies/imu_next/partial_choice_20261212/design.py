"""Fixed constants, indexing and scoring shared by all stages of the new experiment."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
PRIVATE = ROOT.name
BALANCED = "--balanced" in sys.argv
HERE = ROOT / "balanced" if BALANCED else ROOT
METHODS = ("native", "common_g", "rms")
MODES = ("trees128", "trees8", "leaf5", "no_lat")
FOLDS = tuple(range(5))
PANELS = (-1,) + FOLDS     # -1 = known participants
SEEDS = np.arange(101, 141)
FINAL = np.arange(1101, 1141)
LEVELS = (0, 36, 52, 83, 84)
STARTS = np.array([(0, 173)] + [(3+h, 171-h) for h in LEVELS[1:]])
# A and B use the same audio positions. Only A has its center in training.
VIEWS = tuple(f"{side}{h}" for side in "AB" for h in LEVELS) + ("D",)
K = 15
CANDIDATES = {"all": (1, 2, 0), "g_rms": (1, 2)}
DRAWS = 2000


def meta(part):
    table = pd.read_csv(HERE / "records.csv")
    return table[table.part == part].reset_index(drop=True)


def plan(dev):
    # Row order within a group is fixed until this one random permutation.
    assert dev.groupby("group").size().eq(3).all()
    assert dev.group.is_monotonic_increasing
    blocks = np.arange(len(dev)).reshape(-1, 3)
    rng = np.random.default_rng(1212)
    roles = np.stack([rng.permutation(block) for block in blocks])
    forward = np.stack([np.roll(roles, -r, axis=1) for r in range(3)])
    return np.stack((forward, forward[:, :, [1, 0, 2]]))


def layout(roles):
    a, b, c = roles.T
    # Flattened window index 3 * recording + slot.
    train = np.column_stack([3*a+1, 3*c, 3*c+1, 3*c+2]).ravel()
    return train, a, b


def macro(y, pred):
    """15-class macro-F1 in percentage points. Last axis is the target index."""
    assert pred.shape[-1] == len(y) and pred.min() >= 0 and pred.max() < K
    p = pred.reshape(-1, len(y)).astype(np.int32)
    key = K * K * np.arange(len(p))[:, None] + K * y.astype(np.int32) + p
    cm = np.bincount(key.ravel(), minlength=len(p)*K*K).reshape(-1, K, K)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    denom = cm.sum(axis=1) + cm.sum(axis=2)
    return (200 * tp / np.maximum(1, denom)).mean(axis=1).reshape(pred.shape[:-1])


def weights(person):
    # One stratum per official fold. Same order in development and final scoring.
    one = person.drop_duplicates("person").sort_values("person")
    rng = np.random.default_rng(2718)
    w = np.zeros((DRAWS, len(one)), np.int16)
    for f in FOLDS:
        idx = np.flatnonzero(one.fold.to_numpy() == f)
        w[:, idx] = rng.multinomial(len(idx), np.full(len(idx), 1/len(idx)), size=DRAWS)
    assert (w.sum(1) == len(one)).all()
    return one.person.to_numpy(), w


def save(table, name):
    table.to_csv(HERE / name, index=False, float_format="%.10g")
