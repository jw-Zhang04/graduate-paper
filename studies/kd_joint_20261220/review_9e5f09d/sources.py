"""Optional refresh from four supplied archives. Only numeric data are read."""
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from audit import HERE, PANELS, SEEDS, f1, manifest, mixer


def read_controls(folder):
    with ZipFile(folder / "Guard_Audit_9e5f09d.zip") as z:
        steps = pd.read_csv(z.open("judge/results/follow_inner.csv")).set_index(["ds", "h"])
        bounds = pd.read_csv(z.open("judge/results/finalbounds.csv"))
        raw = z.read("judge/results/models.npz")
    assert len(bounds) == 16 and not bounds.duplicated(["ds", "h"]).any()
    assert (bounds.corrections_lb <= bounds.corrections_ub + 1e-6).all()
    controls = {}
    with np.load(BytesIO(raw), allow_pickle=False) as src:
        for ds in PANELS:
            k = manifest(ds).y.nunique()
            op = np.stack([src[f"{ds}_{h}_edges"] for h in range(4)])
            i, j = np.triu_indices(k, 1)
            edge = -k * op[:, i, j]
            np.testing.assert_allclose([mixer(c, k) for c in edge], op[:, :-1], atol=1e-12)
            assert not op[:, -1].any()
            controls[ds + "_edges"] = edge
            controls[ds + "_bias"] = np.stack([src[f"{ds}_{h}_bias"][-1] for h in range(4)])
            controls[ds + "_step"] = steps.loc[ds].loc[range(4), "step"].to_numpy()
    return controls, bounds


def motion(folder):
    # The second study reuses LS10 and P2 from the first. The third uses a separate replay.
    inputs = [
        ("HAR_Audit_7946b2a.zip", "motion_eval.csv.gz",
         {"cpu/f": ["LS10", "P2"], "cpu/m": ["Maximin"]}),
        ("HAR_Evidence_a4d2897.zip", "review/motion_eval.csv.gz",
         {"review/swap/s": ["LS10", "P2", "BothSwap"], "review/extra/e": ["BothSwap2", "BothSwap3"],
          "review/compressed/p": ["Projected", "Scale"]}),
        ("HAR_Replication_7f41489.zip", "study/motion_eval.csv.gz",
         {"study/route/f": ["L", "L_P", "L_X0", "L_X1", "L_X2"]}),
    ]
    frame = manifest("MOT")[["person", "fold", "y"]]
    for name, table, selected in inputs:
        source = Path(name).stem.split("_")[-1]
        with ZipFile(folder / name) as archive:
            pd.testing.assert_frame_equal(frame, pd.read_csv(archive.open(table), compression="gzip"))
            for h, t in frame.groupby("fold"):
                y = t.y.to_numpy()
                for seed in SEEDS:
                    for prefix, arms in selected.items():
                        raw = archive.read(f"{prefix}{h}_{seed}.npz")
                        with np.load(BytesIO(raw), allow_pickle=False) as src:
                            for arm in arms:
                                z = src[arm].astype(float)
                                assert z.shape == (len(y), 6) and np.isfinite(z).all()
                                guess = z.argmax(1)
                                loss = logsumexp(z, axis=1) - z[np.arange(len(y)), y]
                                for person, ix in t.groupby("person").indices.items():
                                    cm = np.bincount(6*y[ix] + guess[ix], minlength=36).reshape(6, 6)
                                    yield (source, h, seed, person, arm, f1(cm), loss[ix].mean())


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    params, bounds = read_controls(folder)
    cpu = pd.DataFrame(motion(folder), columns="source h seed person arm F1 NLL".split())
    assert cpu.groupby(["source", "arm"]).size().eq(24 * 6).all()
    shared = cpu[cpu.arm.isin(["LS10", "P2"])]
    assert shared.groupby(["person", "seed", "arm"])[["F1", "NLL"]].nunique().eq(1).all().all()
    cpu = cpu.drop_duplicates(["person", "seed", "arm"])
    assert len(cpu) == 13 * 24 * 6
    cpu.to_csv(HERE / "motion_cpu.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    bounds.to_csv(HERE / "external_bounds.csv", index=False)
    np.savez_compressed(HERE / "controls.npz", **params)
