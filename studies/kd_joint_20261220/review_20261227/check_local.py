"""Recheck native top-two changes and test the proposed target, without fitting students."""
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZipFile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FAIR = ROOT / "journal_20261226/fair_kd"
DOT = Path.home() / "Downloads/HAR_20261227_七小时期刊研究_新增文件统一交接.zip"
PROJ = ROOT / "mechanism_20261222/projection"
sys.path.insert(0, str(PROJ.parent))
from projection import analyze as old
from projection.targets import balance_mass, project, teacher_parts, total

LABELS = old.TREE


def gains(ds):
    if ds == "AICOS":
        data = pd.read_csv(ROOT / "independent_20261222/results/evaluation.csv")
        bank = old.read_logits(PROJ.parent / "correction/AICOS.npz", ["P"], data)
    else:
        data = old.ref.windows(ds)
        bank = old.ref.predictions(data, ds)
    bank.update(old.read_logits(PROJ / f"{ds}.npz", {"I", "G", "PI"} - bank.keys(), data))
    y = data.y.to_numpy()

    def hits(arm):
        z = bank[arm]
        pred = z.argmax(2)
        rank = (z > z[:, np.arange(len(y)), y, None]).sum(2) + 1
        assert len(z) == 6 and np.array_equal(rank == 1, pred == y)
        return pred, (rank <= 2).astype(int)

    for l, r in [("P", "PI"), ("G", "I")]:
        a, left = hits(l)
        b, right = hits(r)
        d = left - right
        miss = (a != y) & (b != y)
        terms = np.stack([d, d * miss, d * (a == b) * miss, d * ~miss,
                          (a == y) & (b != y), (a != y) & (b == y)])
        for u, ix in data.groupby("person").indices.items():
            yield [ds, l + "-" + r, u, *terms[:, :, ix].mean((1, 2)) * 100]


def target_check(cell):
    ids = cell["source_ids"].ravel()
    y, person = cell["train_y"][ids], cell["train_person"][ids]
    assert set(person).isdisjoint(cell["person"])
    frame = pd.DataFrame(dict(y=y, person=person))
    g = frame.groupby(["person", "y"]).ngroup().to_numpy()
    w = cell["source_weight"]
    W = np.bincount(g, w)
    k = cell["q6"].shape[1]
    budget = .1 * (1 - 1 / k)
    centers = []
    for key in ("q3", "q6"):
        one, rivals, odds = teacher_parts(cell[key], frame)
        mass = .5 * balance_mass(odds, g, w, 2 * budget)
        sums = total(rivals, y, w * mass)
        centers.append(sums / sums.sum(1, keepdims=True))
    rho3, rho = centers
    base = one * (1 - mass[:, None]) + rivals * mass[:, None]
    # project() uses arithmetic group means. Scale the rows to carry the actual loss weights.
    scale = (w * np.bincount(g)[g] / W[g])[:, None]
    out = project(base * scale, rho[y], frame) / scale
    assert out.min() > 0
    np.testing.assert_allclose(out.sum(1), 1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(out[one > 0], 1 - mass, rtol=0, atol=1e-12)
    err = abs(total(out - (1 - budget) * one - budget * rho[y], g, w) / W[:, None]).max()
    assert err < 1e-8
    np.testing.assert_allclose(total(out * (1 - one), y, w), sums, rtol=1e-8, atol=1e-8)
    flat = (1 - np.eye(k)) / (k - 1)
    return err, abs(rho - flat).sum(1).mean() / 2, abs(rho - rho3).sum(1).mean() / 2


if __name__ == "__main__":
    people = pd.DataFrame([row for ds in LABELS for row in gains(ds)],
                          columns="ds pair person top2 both_wrong same_wrong other fix harm".split())
    assert len(people) == 2 * 112
    table = people.groupby(["pair", "ds"]).mean().drop(columns="person")
    overall = table.groupby("pair").mean()
    ref = pd.read_csv(FAIR / "review/centers.csv").query("panel == 'original_tree'").set_index(["pair", "metric"])
    for (pair, ds), row in table.iterrows():
        np.testing.assert_allclose([row.top2, row.fix - row.harm],
                                   [ref.loc[(pair, m), ds] for m in ("top2", "acc")], atol=1e-7)
    print(table.round(6), overall.round(6), sep="\n")
    print("Top-two improvements by person", people.top2.gt(1e-8).groupby(people.pair).sum())
    rows = []
    with ZipFile(DOT) as archive:
        root = next(k.split("/cells/")[0] for k in archive.namelist() if "/20_teacher_source/cells/" in k)
        for ds in LABELS:
            for h in range(4):
                for seed in (9101, 9102):
                    key = f"{root}/cells/{ds}/fold{h}_{seed}.npz"
                    with np.load(BytesIO(archive.read(key)), allow_pickle=False) as cell:
                        assert h not in set(cell["train_fold"])
                        rows.append((ds, *target_check(cell)))
    centers = pd.DataFrame(rows, columns=["ds", "group_error", "TV6_uniform", "TV6_3"])
    print(len(centers), centers.group_error.max(), centers.groupby("ds").mean(), sep="\n")
