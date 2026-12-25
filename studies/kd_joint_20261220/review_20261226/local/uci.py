"""Describe the two acceleration views on the original 17 fit subjects only."""
from pathlib import Path

import numpy as np
import pandas as pd


def inspect():
    root = Path("data/UCI HAR Dataset/train")
    rows = pd.DataFrame({
        "person": np.loadtxt(root / "subject_train.txt", dtype=int),
        "action": np.loadtxt(root / "y_train.txt", dtype=int),
    })
    fit = rows[~rows.person.isin([3, 28, 29, 30])].copy()
    assert fit.person.nunique() == 17 and len(fit) == 5902
    for view in ("total_acc", "body_acc"):
        arrays = [np.loadtxt(root / "Inertial Signals" / f"{view}_{axis}_train.txt")[fit.index]
                  for axis in "xyz"]
        x = np.stack(arrays, axis=2)
        assert x.shape == (len(fit), 128, 3) and np.isfinite(x).all()
        fit[view] = np.sqrt(np.mean(x ** 2, axis=(1, 2)))
    by_person = fit.groupby(["person", "action"]).median()
    assert len(by_person) == 17 * 6
    print("Window counts and median of each person's median RMS")
    print(by_person.groupby("action").median().assign(windows=fit.groupby("action").size()))
    for view in by_person:
        a = by_person[view].unstack()
        print(view, "down > both walk and up", ((a[3] > a[1]) & (a[3] > a[2])).sum(),
              "up > walk", (a[2] > a[1]).sum(), "of", len(a))


if __name__ == "__main__":
    inspect()
