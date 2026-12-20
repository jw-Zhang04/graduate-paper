"""Paired reanalysis of the saved outer predictions. All F1 values are points."""
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

HERE = Path(__file__).resolve().parent
CLOUD = HERE / "cloud"
PEOPLE = np.arange(14)
PRE = ("rms", "center")
MENU = list(product(("linear", "rbf"), PRE, (1, 2)))
WEIGHTS = np.random.default_rng(60577).multinomial(14, np.ones(14) / 14, 20000) / 14


def score(p, u, y):
    p = p.astype(float)
    assert p.min() >= 0 and np.allclose(p.sum(1), 1)
    p /= p.sum(1, keepdims=True)
    nll = -np.log(p[np.arange(len(y)), y].clip(1e-12))
    top = p.argmax(1)
    return np.array([(100 * f1_score(y[u == h], top[u == h], labels=np.arange(12),
                                     average="macro", zero_division=0), nll[u == h].mean())
                     for h in PEOPLE])


def summarize(values):
    avg = np.mean(values, axis=0)
    lo, hi = np.quantile(WEIGHTS @ avg, [.025, .975], axis=0)
    return {f"{metric}_{field}": v for j, metric in enumerate(("f1", "nll"))
            for field, v in zip(("mean", "lo", "hi", "pos_people", "neg_people"),
                                (avg[:, j].mean(), lo[j], hi[j], (avg[:, j] > 0).sum(),
                                 (avg[:, j] < 0).sum()))}


def compare(origin, teacher, students, u, y):
    ts = {k: score(p, u, y) for k, p in teacher.items()}
    ss = {k: score(p, u, y) for k, p in students.items()}
    comparisons = [("wide", "acc")]
    if origin == "local":
        comparisons += [("gyro200", "acc"), ("wide", "acc400")]
    panels = {"preprocessing": [(("rms", src), ("center", src)) for src in ("acc", "wide")]}
    for a, b in comparisons:
        panels[f"{a}-{b}"] = [((pre, a), (pre, b)) for pre in PRE]

    def key(teacher_id, student):
        m, src = teacher_id
        model, pre, t = student
        return f"{model}|{pre}|{src}|{m}|{m}|{t}"

    ce = students["linear|rms|hard|-|-|1"].argmax(1) == y
    summary, cells, errors, primary = [], [], [], []
    for name, values in ss.items():
        model, pre, src, conf, rest, temp = name.split("|")
        if (model, pre, temp) != ("linear", "rms", "1") or conf != rest:
            continue
        f1, nll = values.mean(0)
        teacher_f1 = ts[conf, src][:, 0].mean() if conf != "-" else np.nan
        primary.append(dict(origin=origin, source=src, teacher=conf, teacher_f1=teacher_f1,
                            student_f1=f1, student_nll=nll))
    for change, pairs in panels.items():
        per_teacher, per_student = [], []
        for new, old in pairs:
            fixed = new[1] if change == "preprocessing" else new[0]
            tag = dict(origin=origin, change=change, fixed=fixed)
            dt = ts[new] - ts[old]
            per_teacher.append(dt)
            for model, pre, t in MENU:
                k, r = (key(a, (model, pre, t)) for a in (new, old))
                ds = ss[k] - ss[r]
                per_student.append(ds)
                cells.append(dict(**tag, model=model, student_pre=pre, temperature=t,
                                  new_f1=ss[k][:, 0].mean(), old_f1=ss[r][:, 0].mean(),
                                  new_nll=ss[k][:, 1].mean(), old_nll=ss[r][:, 1].mean(),
                                  **summarize([ds])))
            tc, tb = (teacher[a].argmax(1) == y for a in (new, old))
            sc, sb = (students[key(a, ("linear", "rms", 1))].argmax(1) == y for a in (new, old))
            for subset, mask in (("CE_wrong", ~ce), ("CE_correct", ce)):
                gain = mask & tc & ~tb
                errors.append(dict(**tag, subset=subset, n=mask.sum(), teacher_gain=gain.sum(),
                                   teacher_loss=(mask & tb & ~tc).sum(), old_student=(mask & sb).sum(),
                                   new_student=(mask & sc).sum(), student_gain=(mask & sc & ~sb).sum(),
                                   student_loss=(mask & sb & ~sc).sum(), old_on_gain=(gain & sb).sum(),
                                   new_on_gain=(gain & sc).sum()))
            summary.append(panel(tag, [dt], per_student[-len(MENU):]))
        summary.append(panel(dict(origin=origin, change=change, fixed="both"), per_teacher, per_student))
    return summary, cells, errors, primary


def panel(tag, teachers, students):
    means = np.mean(students, axis=1)
    t = summarize(teachers)
    return dict(**tag, teacher_f1=t["f1_mean"], teacher_f1_lo=t["f1_lo"], teacher_f1_hi=t["f1_hi"],
                cells=len(students), f1_up=(means[:, 0] > 0).sum(), nll_down=(means[:, 1] < 0).sum(),
                **summarize(students))


def read_predictions():
    with np.load(CLOUD / "natural_targets.npz") as a, np.load(CLOUD / "natural_predictions.npz") as b:
        u, y = a["u"].repeat(2), a["y"].repeat(2)
        assert len(y) == 990 and np.array_equal(np.unique(u), PEOPLE)
        held = a["p"][a["u"], :, :, np.arange(len(a["u"]))]
        np.testing.assert_allclose(held.transpose(1, 2, 0, 3, 4), a["individual"].mean(2), atol=1e-6)
        teachers = {(m, s): held[:, i, j].reshape(-1, 12) for i, m in enumerate(PRE)
                    for j, s in enumerate(("acc", "wide"))}
        students = dict(zip(b["names"], b["p"]))
    yield "cloud", teachers, students, u, y
    with np.load(HERE / "refit.npz") as a:
        np.testing.assert_array_equal([a["u"], a["y"]], [u, y])
        local = dict(zip(a["names"], a["p"]))
        ts = {(m, s): a["teacher"][i, j] for i, m in enumerate(PRE)
              for j, s in enumerate(a["sources"])}
    for label, old, new in (("teachers", teachers, ts), ("students", students, local)):
        shared = sorted(old.keys() & new.keys())
        first, second = [np.stack([p[k] for k in shared]) for p in (old, new)]
        print(label, "held decisions changed", (first.argmax(-1) != second.argmax(-1)).sum(),
              "of", first.shape[0] * len(y), "max probability difference", np.abs(first - second).max())
    yield "local", ts, local, u, y


def diagnostics():
    teachers = pd.read_csv(CLOUD / "natural_teacher_folds.csv")
    folds = teachers.groupby("person")
    for metric, chosen in (("train_f1", folds.train_f1.idxmax()), ("train_nll", folds.train_nll.idxmin())):
        print(metric, teachers.loc[chosen, ["source", "teacher"]].value_counts().to_dict())
    results = []
    s = pd.read_csv(CLOUD / "natural_student.csv")
    for mode in ("full", "true_uniform", "mean_uniform"):
        q = s.query("source in ['acc','wide'] and temp == 1").copy()
        if mode == "full":
            q = q[q.conf == q.rest]
        else:
            q = q[(q.rest == "uniform") & (q.conf.str.endswith("_mean") == (mode == "mean_uniform"))]
            q["conf"] = q.conf.str.replace("_mean", "", regex=False)
        frame = q.set_index(["student", "pre", "source", "conf"])[["f1", "nll"]]
        a, b = (frame.xs(m, level="conf") for m in PRE)
        assert len(a) == len(b) == 8
        for metric in frame.columns:
            delta = a[metric] - b[metric]
            results.append([mode, metric, a[metric].mean(), b[metric].mean(), delta.mean(), (delta < 0).sum()])
    pd.DataFrame(results, columns="control metric rms center delta lower_of_8".split()).to_csv(
        HERE / "soft_targets.csv", index=False)

    cal = pd.read_csv(CLOUD / "natural_calibration_folds.csv")
    assert (((cal.test - 1) ^ 1) == cal.calibration - 1).all()
    z = cal.set_index(["student", "pre", "source", "temp", "test", "teacher"])[["nll", "scaled"]]
    diff = z.xs("rms", level="teacher") - z.xs("center", level="teacher")
    results = []
    for pair in range(8):
        keep = (diff.index.get_level_values("test") + 1) // 2 != pair
        per_cell = diff[keep].groupby(level=[0, 1, 2, 3]).mean()
        results.append(["none" if not pair else f"{2*pair-1}+{2*pair}", *per_cell.mean(),
                        (per_cell.scaled < 0).sum()])
    pd.DataFrame(results, columns="omit_pair raw_delta scaled_delta lower_of_16".split()).to_csv(
        HERE / "calibration_sensitivity.csv", index=False)


def history():
    path = HERE.parents[1] / "experiments/wrist_eligibility"
    pam = pd.read_csv(path / "pamap_metrics.csv").query("split == 'loso' and subject != 'pooled'")
    opp = pd.read_csv(path / "external/metrics.csv")
    df = pd.concat([pam.assign(config="pam_wrist"), opp]).query("rule == 'strict' and scope == 'complete'")
    df.model = df.model.replace("nystroem_rbf", "rbf")
    x = df.groupby(["config", "model", "method"])[["macro_f1", "nll"]].mean().unstack()
    out = pd.DataFrame(dict(teacher_f1=100*(x.macro_f1.multi_teacher - x.macro_f1.wrist_ce),
                            student_f1=100*(x.macro_f1.multi_kd - x.macro_f1.wrist_kd),
                            student_nll=x.nll.multi_kd - x.nll.wrist_kd))
    old = pd.read_csv(CLOUD / "history_wrist.csv").set_index(["config", "model"]).loc[out.index]
    np.testing.assert_allclose(out.student_f1, old.extra_teacher_effect)
    np.testing.assert_allclose(out.teacher_f1, old.infer_delta)
    out.to_csv(HERE / "wrist.csv")


if __name__ == "__main__":
    outputs = [[], [], [], []]
    for data in read_predictions():
        for table, rows in zip(outputs, compare(*data)):
            table.extend(rows)
    summary, cells, errors, primary = map(pd.DataFrame, outputs)
    main = summary.query("origin=='cloud' and change=='preprocessing' and fixed=='both'").iloc[0]
    reference = pd.read_csv(CLOUD / "natural_descriptive_16.csv", index_col=0)
    for metric in ("F1", "NLL"):
        np.testing.assert_allclose([main[f"{metric.lower()}_{k}"] for k in ("mean", "lo", "hi")],
                                   reference.loc[metric, ["mean", "lo", "hi"]].values)
    assert (errors.student_gain - errors.student_loss == errors.new_student - errors.old_student).all()
    for name, out in zip(("summary", "cells", "errors", "primary"), (summary, cells, errors, primary)):
        out.to_csv(HERE / f"{name}.csv", index=False)
    print(summary.round(5).to_string(index=False))
    diagnostics()
    history()
