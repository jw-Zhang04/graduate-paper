"""Shared feature extraction and fixed forests."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OLD = HERE.parents[2] / 'partial_choice_20261212'
sys.path.insert(0, str(OLD))
from design import METHODS, SEEDS, FINAL, FOLDS, macro, CANDIDATES
from fit import forest
from prepare import process, initialize

CACHE = Path('D:/Work/毕业论文/data/ExtraSensory_intake')
PRIVATE = CACHE / OLD.name


def fit_seeds(spec):
    x,y,t,ss = spec
    return np.stack([forest(s,1).fit(x,y).predict(t) for s in ss]).astype(np.int8)


def choose(scores):
    order = np.asarray(CANDIDATES['all'])
    return int(order[np.argmax(scores[order])])
