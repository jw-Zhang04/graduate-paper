"""Use the existing cohorts, student, archived predictions and their exact label order."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "selection"))
from run_selection import ce, np, pd, torch, FOLDS, OUT, steps, inputs, teacher_dir
from menu import supervision

RESULT = HERE / "results"
DEEP = ROOT / "stairs_control/results"
DS = ("KU", "MOT", "WISDM")
SEEDS = ce.SEEDS


def classes(ds):
    # walk, run, stairs, stand, sit
    assert ds in DS
    native = "walk run stairs sit stand" if ds == "WISDM" else "stairs stairs walk run stand sit"
    return np.array(["walk run stairs stand sit".split().index(a) for a in native.split()], dtype=np.int64)


def directory(ds, h, seed):
    return OUT / ds / f"fold{h}_{seed}"


def targets(ds, d, h):
    t = d[d.fold != h].reset_index(drop=True)
    with np.load(teacher_dir(ds) / "targets.npz") as old:
        q = supervision(t, old, (h,))
    out = {"tree": (q["PG2"], q["E2"])}
    if ds == "WISDM":
        with np.load(DEEP / f"selection/targets{h}.npz") as a:
            np.testing.assert_array_equal(a["person"], t.person)
            np.testing.assert_array_equal(a["y"], t.y)
            out["deep"] = (a["PG"], a["E"])
    return out


def original(ds, h, seed, teacher="tree"):
    if teacher == "tree":
        with np.load(directory(ds, h, seed) / "scores.npz") as a:
            return {k: a[k if k == "CE" else k + "2"] for k in ("CE", "PG", "E", "G", "U")}
    assert ds == "WISDM" and teacher == "deep"
    with np.load(DEEP / f"selection/outer/fold{h}_{seed}.npz") as a:
        return {k: a["CE_600" if k == "CE" else k + "50_600"] for k in ("CE", "PG", "E", "G", "U")}


def reference(ds, test, teacher="tree"):
    if ds == "WISDM":
        path = DEEP / "deep_reference.npz" if teacher == "deep" else OUT / ds / "ref_acc.npz"
        with np.load(path) as a:
            q = a["reference"]
            assert a["valid"].sum() == 21268
            np.testing.assert_array_equal(np.isfinite(q).all(1), a["valid"])
            return q
    with np.load(teacher_dir(ds) / "targets.npz") as a:
        return a["reference"][test.paired_row.to_numpy()]


def frames(ds):
    return (pd.read_csv(OUT / ds / "train.csv.gz"), pd.read_csv(OUT / ds / "evaluation.csv.gz"))
