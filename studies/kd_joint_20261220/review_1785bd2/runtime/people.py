"""Do local and cloud training agree on which held-out users lose macro F1?"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ARMS = ["CE", "H50", "G50", "U50", "E50", "P50"]


def scores(name, view):
    f = pd.read_csv(HERE.parent/f"{name}.csv.gz")
    s = f[f.view == view].pivot(index=["fold", "person", "seed"], columns="arm", values="F1")[ARMS]
    assert s.groupby(level="person").size().eq(6).all() and np.isfinite(s).all().all()
    return s


rows = []
for ds, view, n in [("MOT", "other", 24), ("WISDM", "external", 48)]:
    local, cloud = scores(ds+"_scores", view), scores("cloud_f1", view)
    assert local.index.equals(cloud.index) and len(local) == n*6
    for pair in ("E50-CE", "E50-H50", "U50-G50", "E50-U50", "P50-E50"):
        a, b = pair.split("-")
        x, y = [(f[a]-f[b]).groupby(level="person").mean().to_numpy() for f in (local, cloud)]
        u, v = [np.where(abs(d) <= 1e-10, 0, np.sign(d)) for d in (x, y)]
        counts = [(u+v == -2).sum(), (u+v == 2).sum(), (u*v < 0).sum(), (u*v == 0).sum()]
        assert sum(counts) == n
        rows.append([ds, view, pair, n, x.mean(), y.mean(), *counts])

fields = "dataset view pair n local_F1_delta cloud_F1_delta both_negative both_positive opposite either_tied"
pd.DataFrame(rows, columns=fields.split()).to_csv(HERE/"people.csv", index=False, float_format="%.8f")
