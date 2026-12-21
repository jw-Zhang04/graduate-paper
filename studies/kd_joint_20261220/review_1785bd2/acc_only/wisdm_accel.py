"""WISDM 507 phone test windows. Only the accelerometer determines membership and timing."""
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"motion_kd/capacity"))
from wisdm import ACT, DEST, SEC, pools, signal, stream

SOURCE = pools.ROOT.parents[1]/"data/WISDM_507.zip"


def build():
    """Return window index, float32 [N,100,3] raw acceleration and person/activity audit."""
    rows, windows, audit = [], [], []
    with ZipFile(SOURCE) as z:
        for p in range(1600, 1651):
            acc = stream(z, p, "accel")
            eligible = set(acc) == set(ACT)
            for y, a in enumerate(ACT):
                if a not in acc:
                    audit.append((p, a, False, 0, 0, None, None, None, 0, 0))
                    continue
                x = acc[a].drop_duplicates()
                t = x.time.to_numpy()
                assert np.all(np.diff(t) > 0)
                count = (t[-1]-t[0])//(2*SEC)
                accepted = 0
                if eligible:
                    xyz = x.values[:, 1:]
                    for i in range(count):
                        start = t[0]+i*2*SEC
                        v = signal(t, xyz, start)
                        if v is not None:
                            rows.append((p, y, i, start))
                            windows.append(v)
                            accepted += 1
                audit.append((p, a, eligible, len(x), len(acc[a])-len(x), np.median(np.diff(t))/1e6,
                              t[0], t[-1], count, accepted))
    columns = "person act eligible n_acc dup_acc acc_ms first_ns last_ns possible valid"
    info = pd.DataFrame(audit, columns=columns.split(), dtype=object).astype(
        {"first_ns": "Int64", "last_ns": "Int64"}).infer_objects()
    d = pd.DataFrame(rows, columns=["person", "y", "window", "start_ns"])
    # Assign the original test folds only after constructing every accelerometer window.
    old = pd.read_csv(DEST/"index.csv.gz", usecols=["person", "fold"]).drop_duplicates()
    assert old.person.is_unique and old.groupby("fold").size().tolist() == [12]*4
    d.insert(3, "fold", d.person.map(old.set_index("person").fold).fillna(-1).astype("int64"))
    raw = np.stack(windows).astype("float32")
    assert raw.shape == (len(d), 100, 3) and np.isfinite(raw).all()
    assert d.groupby("person").y.nunique().eq(len(ACT)).all()
    assert not d.duplicated(["person", "y", "start_ns"]).any()
    return d, raw, info
