"""Rebuild aligned PAMAP2 windows and score frozen balanced models on CPU."""
from pathlib import Path
from zipfile import ZipFile
import sys
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
MIX = HERE.parent
SITES = ["wrist", "chest", "ankle"]
LABELS = {4: 0, 5: 1, 2: 2, 3: 3, 12: 4, 13: 4}
PEOPLE = range(101, 107)
sys.path.insert(0, str(MIX))
from mix_score import ARMS, PAIRS, ACTIONS


def windows(write=False):
    """Return common five-class index and raw acceleration [site, window, time, axis]."""
    rows, waves = [], []
    cols = [0, 1, 4, 5, 6, 21, 22, 23, 38, 39, 40]
    with ZipFile(MIX.parents[2]/"data/PAMAP2_Dataset.zip") as archive:
        for who in PEOPLE:
            with archive.open(f"PAMAP2_Dataset/Protocol/subject{who}.dat") as f:
                d = pd.read_csv(f, header=None, sep=r"\s+", usecols=cols)
            t, y = d[0].values, d[1].values
            x = d[cols[2:]].to_numpy(dtype="float32").reshape(-1, 3, 3)
            valid = np.isfinite(x).all((1, 2)) & (x != 0).any(2).all(1)
            labels = np.where(valid, y, 0)
            dt = np.diff(t)
            cut = (np.diff(labels) != 0) | ~np.isclose(dt, .01, atol=1e-8, rtol=0)
            edges = np.r_[0, np.flatnonzero(cut)+1, len(y)]
            starts = np.array([k for i, j in zip(edges, edges[1:]) if labels[i] in LABELS
                               for k in range(i, j-199, 200)], dtype=int)
            ix = starts[:, None] + np.arange(200)
            assert (np.diff(starts) >= 200).all() and valid[ix].all()
            assert (y[ix] == y[starts, None]).all()
            np.testing.assert_allclose(np.diff(t[ix]), .01, rtol=0, atol=1e-8)
            waves.append(x[ix].reshape(-1, 100, 2, 3, 3).mean(2))
            rows.append(pd.DataFrame(dict(person=who, row=starts, original=y[starts].astype(int))))
    table = pd.concat(rows, ignore_index=True)
    table["action"] = table.original.map(LABELS)
    counts = pd.crosstab(table.person, table.action).reindex(index=PEOPLE, columns=range(5), fill_value=0)
    counts.columns = ACTIONS
    counts["complete"] = counts.gt(0).all(axis=1)
    keep = table.person.map(counts.complete).to_numpy()
    table = table[keep].reset_index(drop=True)
    x = np.concatenate(waves)[keep].transpose(2, 0, 1, 3).copy()
    assert x.shape == (3, len(table), 100, 3) and len(table) and np.isfinite(x).all()
    if write:
        print(counts, flush=True)
        counts.to_csv(HERE/"coverage.csv")
        table.to_csv(HERE/"index.csv.gz", index=False)
    return table, x


def infer(x):
    import torch
    sys.path.insert(0, str(MIX.parent/"base_ce"))
    from model import Student, predict
    torch.set_num_threads(1)
    net = Student("motion", 5).eval()
    inputs = torch.from_numpy(x.reshape(-1, 100, 3))
    outputs = {}
    for h, seed in PAIRS:
        stem = f"f{h}_{seed}"
        states = torch.load(MIX/"runs"/(stem+".pt"), map_location="cpu", weights_only=True)
        for arm in ARMS:
            net.load_state_dict(states["equal_"+arm])
            z = torch.cat([predict(net, b) for b in inputs.split(512)])
            assert z.shape == (len(inputs), 5) and torch.isfinite(z).all()
            outputs[stem+"_equal_"+arm] = z.argmax(1).numpy().reshape(3, -1).astype("uint8")
        print(stem, flush=True)
    np.savez_compressed(HERE/"classes.npz", **outputs)


if __name__ == "__main__":
    table, x = windows(write=True)
    infer(x)
