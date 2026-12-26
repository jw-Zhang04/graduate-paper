"""Recount the cloud CNN predictions and pair them with dot's development runs."""
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ZIP = HERE.parents[3] / "archives/HAR_20261226/cloud/HAR_Transfer_f89e77c2.zip"
DOT = next((HERE.parent / "delivery/reproduction").glob("MOT*.zip"))
ROOT = ZIP.stem + "/results/"
LABELS = {"MOT": "down up walk run stand sit", "UCI": "walk up down sit stand lie"}
CM = [f"cm_{i}{j}" for i in range(6) for j in range(6)]
SCORES = ["F1", *[f"F1_{i}" for i in range(6)]]
KEYS = ["dataset", "view", "person"]


def read(z, name):
    return pd.read_csv(BytesIO(z.read(name)))


def check_scores(frame):
    cm = frame[CM].to_numpy().reshape(-1, 6, 6)
    f1 = 200 * cm.diagonal(axis1=1, axis2=2) / (cm.sum(1) + cm.sum(2))
    np.testing.assert_array_equal(cm.sum((1, 2)), frame.windows)
    np.testing.assert_allclose(frame[SCORES], np.c_[f1.mean(1), f1], atol=1e-8, rtol=0)
    return cm


def recount(z):
    files = [n for n in z.namelist() if n.startswith(ROOT + "logits/") and n.endswith(".npz")]
    assert len(files) == 480
    assert {Path(n).stem for n in files} == {Path(n).stem for n in z.namelist() if n.endswith(".pt")}
    ids, rows = {}, []
    for name in files:
        token = Path(name).stem
        kind = token.split("_")[0] if token.startswith(("direct_", "path_")) else "train"
        frame = read(z, ROOT + f"{kind}/{token}.csv").sort_values("person")
        ds = frame.dataset.iloc[0] if kind == "direct" else "UCI"
        fold = frame.v.iloc[0]
        cm = check_scores(frame)
        with np.load(BytesIO(z.read(name)), allow_pickle=False) as x:
            y, people, scores = x["y"], x["person"], x["logits"].astype(float)
            order = np.c_[x["row"], people, y]
        np.testing.assert_array_equal(order, ids.setdefault((ds, fold), order))
        np.testing.assert_array_equal(np.unique(people), frame.person)
        nll = np.logaddexp.reduce(scores, axis=1) - scores[np.arange(len(y)), y]
        cells = 6 * y + scores.argmax(1)
        for i, person in enumerate(frame.person):
            mask = people == person
            np.testing.assert_array_equal(np.bincount(cells[mask], minlength=36), cm[i].ravel())
            np.testing.assert_allclose(nll[mask].mean(), frame.NLL.iloc[i], atol=1e-8, rtol=0)
        rows.append(frame.assign(dataset=ds, experiment=kind))
    df = pd.concat(rows, ignore_index=True)
    for ds, n in [("MOT", 24), ("UCI", 17)]:
        folds = [ids[ds, i] for i in range(4)]
        assert sum(len(np.unique(f[:, 1])) for f in folds) == len(np.unique(np.vstack(folds)[:, 1])) == n
    assert df.windows.sum() == 785152
    print(df.groupby("experiment").windows.agg(["size", "sum"]))
    return df


def effects(p):
    d3, d6 = p.plus3 - p.base3, p.plus6 - p.base6
    return pd.DataFrame({"gain3": d3, "gain6": d6, "I": d6 - d3,
                         "gap0": p.base6 - p.base3, "gap1": p.plus6 - p.plus3})


def matched(z, df, students):
    cnn = df.query("experiment == 'direct'")
    trees = pd.concat([read(z, ROOT + f"teachers/threefold_{d}_{v}.csv")
                       for d in LABELS for v in ("body", "total")])
    check_scores(trees)
    combined = pd.concat([cnn, trees, students])
    counts = combined[CM].to_numpy().reshape(-1, 6, 6).sum(2)
    support = pd.DataFrame(counts, index=pd.MultiIndex.from_frame(combined[KEYS]))
    assert support.groupby(level=KEYS).nunique().eq(1).all().all()
    ref = read(z, ROOT + "tables/matched_by_person.csv")
    rows = []
    for family in ("split", "native"):
        tree = trees[trees.family.isin(["both", family])]
        for ds, names in LABELS.items():
            def paired(data):
                return data[data.dataset == ds].pivot_table(index=KEYS, columns="condition", values=SCORES)

            t, c, s = paired(tree), paired(cnn), paired(students)
            for col, action in zip(SCORES, ["macro", *names.split()]):
                pair = effects(t[col]).add_prefix("tree_").join(effects(c[col]).add_prefix("cnn_"))
                pair["KD6_vs_KD3_plus"] = s[col].plus6 - s[col].plus3
                pair["KD6_vs_LS_plus"] = s[col].plus6 - s[col].LS10
                pair["D"] = pair.cnn_I - pair.tree_I
                if action == "macro":
                    expected = ref[(ref.dataset == ds) & (ref.family == family)].set_index(KEYS)
                    np.testing.assert_allclose(pair.D, expected.loc[pair.index, "CNN-I"], atol=1e-8)
                cross = pair.xs("body", level="view") - pair.xs("total", level="view")
                cross = cross.reset_index().assign(view="body-total").set_index(KEYS)
                rows.append(pd.concat([pair, cross]).reset_index().assign(action=action, family=family))
    out = pd.concat(rows, ignore_index=True)
    keys = ["dataset", "view", "family", "action"]
    summary = out.groupby(keys, sort=False).mean(numeric_only=True).drop(columns="person")
    summary["positive_D"] = out.D.gt(0).groupby([out[c] for c in keys], sort=False).sum()
    summary.to_csv(HERE / "direct_by_action.csv", float_format="%.6f")
    print(summary.query("family == 'split' and action == 'macro'").round(3).to_string())


def transfer(z, dot, df):
    students = [df.query("experiment == 'train' and rep == 'rms'")]
    teachers = []
    for v in ("body", "total"):
        for mode, file in [("base", "outer"), ("plus", "plus_fixed600")]:
            x = read(dot, f"runs/{mode}/MOT-{v}/{file}.csv")
            if mode == "base":
                x = x[x["mode"] == "common600"]
            x = x.query("rep == 'rms' and seed in [9101,9102] and arm != 'CE'")
            if mode == "plus":
                x = x[x.arm != "LS10"]
            check_scores(x)
            students.append(x.assign(dataset="MOT", view=v, condition=x.arm.str.replace("KD", mode)))
        teachers.append(read(dot, f"runs/oof/MOT-{v}/oof_member_scores.csv").assign(dataset="MOT", view=v))
        for h in range(4):
            teachers.append(read(z, ROOT + f"teachers/UCI_{v}_{h}.csv").assign(dataset="UCI"))
    t = pd.concat(teachers).query("level == 'ensemble_soft'")
    check_scores(t)
    t = t.assign(condition=t.teacher + t["axes"].astype(str)).pivot(index=KEYS, columns="condition", values="F1")
    students = pd.concat(students)
    assert students.groupby(KEYS + ["condition"]).seed.nunique().eq(2).all()
    s = students.pivot_table(index=KEYS, columns="condition", values="F1")
    ref = read(z, ROOT + "tables/by_person.csv").query("rep == 'rms'").set_index(KEYS)
    for data, prefix in [(s, "S"), (t, "T")]:
        for c in data.columns:
            np.testing.assert_allclose(data[c], ref.loc[data.index, c if c == "LS10" else prefix+c], atol=1e-8)
    out = effects(t).add_prefix("teacher_").join(effects(s).add_prefix("student_"))
    out["teacher_plus6"], out["LS10"] = t.plus6, s.LS10
    out["plus6_vs_LS"] = s.plus6 - s.LS10
    out["G"] = out.student_I - out.teacher_I
    cross = out.xs("body", level="view") - out.xs("total", level="view")
    np.testing.assert_allclose(cross.G, ref.xs("body-total", level="view").loc[cross.index, "G"], atol=1e-8)
    out = pd.concat([out, cross.reset_index().assign(view="body-total").set_index(KEYS)])
    out.groupby(["dataset", "view"]).mean().to_csv(HERE / "transfer.csv", float_format="%.6f")
    return students


if __name__ == "__main__":
    with ZipFile(ZIP) as cloud, ZipFile(DOT) as dot:
        data = recount(cloud)
        students = transfer(cloud, dot, data)
        matched(cloud, data, students)
