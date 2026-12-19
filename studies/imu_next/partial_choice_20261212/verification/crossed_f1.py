"""Exact two-endpoint macro-F1 decomposition. Uses only archived development predictions."""
import csv
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
DIAG = OUT.parent / "diagnostics"
METHODS = ("native", "common_g")
CELLS = ("AA", "AB", "BA", "BB")
STRATA = ("both_wrong", "native_only_wrong", "g_only_wrong", "both_correct")
TERMS = ("tp", "denominator", "wrong_to_right", "right_to_wrong", "wrong_to_wrong")
CONTRASTS = {"B_motion": (0, 0, 1, -1), "A_motion": (1, -1, 0, 0),
             "interaction": (1, -1, -1, 1), "previous_diagonal": (1, 0, 0, -1)}
ONE_HOT = np.eye(15, dtype=np.int8)


def endpoint_parts(y, real, before, after):
    """Return an additive contribution per decision, including changed wrong predictions."""
    old, new = ONE_HOT[before], ONE_HOT[after]
    was, now = before == y, after == y
    tp0, tp1 = real[was].sum(0), real[now].sum(0)
    d0, d1 = real.sum(0) + old.sum(0), real.sum(0) + new.sum(0)
    f0, f1 = 200*tp0/d0, 200*tp1/d1
    dtp = real * (now.astype(int) - was)[:, None] * (1/d0 + 1/d1)
    dden = (old - new) * ((tp0 + tp1) / (d0*d1))
    # Check each class before combining classes, seeds, directions or treatments.
    np.testing.assert_allclose(100*(dtp + dden).sum(0), f1 - f0, rtol=0, atol=1e-10)
    tp, den = 100*dtp.mean(1), 100*dden.mean(1)
    total = tp + den
    terms = np.column_stack([tp, den, total*(~was & now), total*(was & ~now), total*(~was & ~now)])
    return terms, (f0.mean(), f1.mean())


def breakdown(y, mode):
    with np.load(DIAG / f"crossed_{mode}.npz") as z:
        for name, ref in (("cells", CELLS), ("methods", METHODS), ("levels", (0, 36, 52, 83, 84)),
                          ("seeds", np.arange(101, 141))):
            np.testing.assert_array_equal(z[name], ref)
        p = z["pred"]
    assert p.shape == (2, 40, 2, 4, 5, 582, 2) and 0 <= p.min() <= p.max() < 15
    real = ONE_HOT[y]
    # Predictions are already indexed by recording after the three rounds in each direction.
    score = np.zeros((2, 40, 2, 4, 2))
    parts = np.zeros((2, 40, 2, 4, 4, len(TERMS)))
    sizes = np.zeros((4, 4), dtype=int)
    for d, seed, cell in np.ndindex(2, 40, 4):
        old = p[d, seed, :, cell, 0].reshape(2, -1)
        new = p[d, seed, :, cell, 3].reshape(2, -1)
        # Both methods share the same stratum per window, determined only at h=0.
        bucket = 2*(old[0] == y) + (old[1] == y)
        group = np.eye(4)[bucket].T
        sizes[cell] += np.bincount(bucket, minlength=4)
        for m in range(2):
            terms, value = endpoint_parts(y, real, old[m], new[m])
            parts[d, seed, m, cell] = group @ terms
            score[d, seed, m, cell] = value
    assert np.all(sizes.sum(1) == len(y)*80)
    np.testing.assert_allclose(parts[..., :2].sum(-1), parts[..., 2:].sum(-1), atol=1e-10, rtol=0)
    direct = score[..., 1] - score[..., 0]
    np.testing.assert_allclose(parts[..., :2].sum((-2, -1)), direct, atol=1e-10, rtol=0)
    return score, parts, sizes


def rows(mode, y):
    score, parts, sizes = breakdown(y, mode)
    query = "mode == @mode and metric == 'macro_f1'"
    cells = pd.read_csv(DIAG / "crossed_cells.csv").query(query).set_index(["cell", "h"])
    refs = pd.read_csv(DIAG / "crossed_contrasts.csv").query(query).set_index("contrast")
    for ci, cell in enumerate(CELLS):
        for hi, h in enumerate((0, 83)):
            archived = cells.loc[(cell, h), list(METHODS)].to_numpy()
            np.testing.assert_allclose(score[:, :, :, ci, hi].mean((0, 1)), archived, atol=1e-7, rtol=0)

    # Sum h=0 strata within each cell. Across cells the same stratum may have different members.
    direct = score[..., 1] - score[..., 0]
    overall = direct[:, :, 0] - direct[:, :, 1]
    masks = {**dict(zip(CELLS, np.eye(4))), **CONTRASTS}
    for name, weights in masks.items():
        by_method = np.einsum("dsmcbt,c->dsmbt", parts, weights)
        gap = by_method[:, :, 0] - by_method[:, :, 1]
        predicted = gap[..., :2].sum((-2, -1))
        np.testing.assert_allclose(predicted, overall @ weights, rtol=0, atol=1e-10)
        if name in CONTRASTS:
            target = refs.loc[name]
            np.testing.assert_allclose(predicted.mean(), target.estimate, rtol=0, atol=1e-7)
            assert (predicted.mean(0) > 1e-10).sum() == target.positive_seeds
            assert (predicted.mean(0) < -1e-10).sum() == target.negative_seeds
        for stratum in (*STRATA, "all"):
            block = by_method.sum(axis=3) if stratum == "all" else by_method[:, :, :, STRATA.index(stratum)]
            pair = block[..., :2].sum(-1)
            per_seed = (pair[:, :, 0] - pair[:, :, 1]).mean(0)
            terms = (block[:, :, 0] - block[:, :, 1]).mean((0, 1))
            support = {}
            if name in CELLS:
                counts = sizes[CELLS.index(name)]
                n = counts.sum() if stratum == "all" else counts[STRATA.index(stratum)]
                support = dict(paired_decisions=n, decision_pct=100*n/counts.sum())
            yield dict(mode=mode, comparison=name, stratum=stratum, **support,
                       native=pair[:, :, 0].mean(), common_g=pair[:, :, 1].mean(),
                       gap_change=per_seed.mean(), **dict(zip(TERMS, terms)),
                       positive_seeds=int((per_seed > 1e-10).sum()),
                       negative_seeds=int((per_seed < -1e-10).sum()))


if __name__ == "__main__":
    ids = set(pd.read_csv(OUT.parent / "roles.csv", usecols=list("ABC"), dtype=str).to_numpy().ravel())
    with (OUT.parent / "records.csv").open(encoding="utf8") as stream:
        fields = next(csv.reader([next(stream)]))
        keep = (line for line in stream if line.partition(",")[0] in ids)
        meta = pd.DataFrame(csv.DictReader(keep, fieldnames=fields))
    assert meta.part.eq("dev").all() and meta.record.nunique() == len(ids) == 582
    y = np.repeat(meta.class_id.to_numpy(dtype=int), 2)
    assert len(y) == 1164 and np.array_equal(np.unique(y), np.arange(15))
    result = pd.DataFrame(row for mode in ("trees128", "no_lat") for row in rows(mode, y))
    result.to_csv(OUT / "crossed_f1.csv", index=False, float_format="%.12g")
    print(result[result["mode"] == "trees128"].to_string(index=False, float_format="%.4f"))
