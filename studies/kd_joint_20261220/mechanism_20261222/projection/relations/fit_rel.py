"""Freeze the training-only pair decisions before fitting any outer student."""
from pathlib import Path
from tempfile import TemporaryDirectory
from functools import partial
import numpy as np
import pandas as pd

from gates import edges, apply
from screen_pairs import select, base, torch, projected, teacher_parts, FOLDS
from fit_joint import fit_panel, SEEDS
from strength.support import archive

HERE = Path(__file__).resolve().parent
P = HERE.parent


def labels(e, frame, w, seed, h, *, decisions):
    p2, _, ls, _ = projected(teacher_parts(e, frame), frame, w)
    y = frame.y.values
    g = frame.groupby(["person", "y"]).ngroup().to_numpy()
    assert h not in frame.fold.values
    gates = decisions.loc[h]
    assert list(zip(gates.y, gates.c)) == edges(e.shape[1])
    q, stats = apply(p2, ls, g, y, w, gates.keep.to_numpy(), controls=True)
    stats["rms_to_ls"] = np.sqrt(np.average(((p2 - ls) ** 2).sum(1), weights=w))
    return q, p2, stats


if __name__ == "__main__":
    base.setup()
    print(torch.__version__, torch.cuda.get_device_name(), flush=True)
    tab = pd.read_csv(HERE / "inner.csv.gz")
    stored = pd.read_csv(HERE / "gates.csv")
    assert len(stored) == 220
    pd.testing.assert_frame_equal(stored, select(tab), atol=1e-10, rtol=0)
    # Isolation check: recompute every gate with only its own three non-outer folds.
    for h in FOLDS:
        sub = tab.loc[tab.h == h]
        assert h not in set(sub.a) | set(sub.b) | set(sub.v)
        pd.testing.assert_frame_equal(
            stored[stored.h == h].reset_index(drop=True), select(sub), atol=1e-10, rtol=0
        )
    previous = pd.read_csv(P / "training.csv").set_index(["panel", "h", "seed"])
    keys = {(ds, h, s) for ds in base.TREE if ds != "AICOS" for h in FOLDS for s in SEEDS}
    source = {}
    for key, blob in archive("reviewer_views", ".npz", keys):
        with np.load(blob) as f:
            source[key] = f["ids"], f["q_syncE"]
    assert set(source) == keys
    log = []
    with TemporaryDirectory() as tmp, torch.cuda.stream(torch.cuda.Stream()):
        for ds in ("KU", "MOT", "WISDM", "AICOS"):
            options = stored.loc[stored.panel == ds].set_index("h")
            make = partial(labels, decisions=options)
            log.extend(fit_panel(ds, source, Path(tmp), previous, HERE, make))
            pd.DataFrame(log).to_csv(HERE / "training.csv", index=False)
    torch.cuda.synchronize()
    assert len(log) == 96 and not source
