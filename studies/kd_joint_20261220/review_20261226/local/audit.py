"""在毕业论文仓库根目录运行  .\.venv\Scripts\python.exe -B <本文件>
复核 f2c0bfde 对应的开发人群。只重拟合树，默认核对本目录两份表，--export 可重新导出。
KU 与 MOT 为六动作留人树实验。WM 为另一个五动作双源实验，只核查选步与曲线。
"""
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score

ROOT = Path("studies/kd_joint_20261220").resolve()
HERE = Path(__file__).resolve().parent
PROJ = ROOT / "mechanism_20261222/projection"
sys.path.insert(0, str(ROOT / "selection"))
import cohorts
from inputs import teacher_features

sys.path.insert(0, str(PROJ))
import targets as pr


def signals():
    for ds in ("KU", "MOT"):
        directory = ROOT / "selection/results" / ds
        d = pd.read_csv(directory / "train.csv.gz")
        idx = pd.read_csv(directory / "evaluation.csv.gz").paired_row.to_numpy()
        assert d.groupby("person").fold.nunique().max() == 1 and (idx >= 0).all()
        cache = cohorts.teacher_dir(ds)
        cohorts.verify_ledger(d, cache)
        with np.load(cache / "targets.npz") as data:
            saved = {key: data[key] for key in ("reference", "E0", "E1", "E2", "E3")}
        if ds == "KU":
            check, x, _ = cohorts.ku_windows(True)
            pd.testing.assert_frame_equal(check, d)
            yield ds, d, x, idx, saved
            continue
        total, body = [None] * len(d), [None] * len(d)
        with ZipFile("data/MotionSense_A_DeviceMotion.zip") as raw:
            for (person, y, trial), group in d.groupby(["person", "y", "trial"]):
                name = ["dws", "ups", "wlk", "jog", "std", "sit"][y]
                a = pd.read_csv(raw.open(f"A_DeviceMotion_data/{name}_{trial}/sub_{person}.csv"))
                g, u, w = [a[[s + "." + c for c in "xyz"]].to_numpy()
                           for s in ("gravity", "userAcceleration", "rotationRate")]
                all_x, body_x = np.c_[g + u, w], np.c_[u, w]
                for i, start in zip(group.index, group.start):
                    total[i] = all_x[start:start + 100]
                    body[i] = body_x[start:start + 100]
        # 与原始训练保持同样的堆叠顺序和浮点精度，避免统计量末位变化影响树分裂。
        yield ds, d, np.stack(total).astype("f"), idx, saved
        yield "MOT-body", d, np.stack(body).astype("f"), idx, None


def forest(x, y, train):
    model = ExtraTreesClassifier(n_estimators=128, min_samples_leaf=5, criterion="entropy",
        max_features=8, class_weight="balanced", random_state=7201, n_jobs=1)
    model.fit(x[train], y[train])
    return model.predict_proba(x[~train]).astype("f")


def soften(p):
    t = np.sqrt(p.astype(float).clip(1e-9))
    return t / t.sum(axis=1, keepdims=True)


def tree_scores(d, t, log_rms, idx, saved, pool):
    y, f, p = d.y.to_numpy(), d.fold.to_numpy(), d.person.to_numpy()

    def score(x):
        q = np.empty((len(y), 6), dtype="f")
        for h in range(4):
            q[f == h] = forest(x, y, f != h)
        if x.shape[1] == 64 and saved is not None:
            np.testing.assert_array_equal(soften(q), saved["reference"])
        pred = q.argmax(1)
        return np.stack([100 * f1_score(y[j], pred[j], labels=np.arange(6),
                                        average=None, zero_division=0)
                         for person in np.unique(p) for j in [idx[p[idx] == person]]])

    plus = np.c_[t[:, :32], log_rms]
    scores = np.stack(list(pool.map(score, [t[:, :32], plus, t, np.c_[plus, t[:, 32:]]])))
    result = pd.DataFrame(scores.mean(1), columns="down up walk run stand sit".split())
    result["macro_f1"] = scores.mean((1, 2))
    result["axes"] = [3, 3, 6, 6]
    result["log_rms"] = [0, 1, 0, 1]
    result["people"] = scores.shape[1]
    result["eval_windows"] = len(idx)
    # Compare +RMS to the same sensor set, after averaging six actions per person.
    improved = (scores[1::2].mean(2) > scores[::2].mean(2)).sum(1)
    result["improved"] = pd.array([None, improved[0], None, improved[1]], dtype="Int64")
    return result


def direction(d, t, log_rms, saved, pool):
    # 与 CNN 先导相同，两个教师均不加幅值，先排除外折和被打分者所在折。
    f = d.fold.to_numpy()
    def fit(pair):
        train = ~np.isin(f, pair)
        ans = {}
        for width in ([32, 64] if saved is None else [32]):
            q = np.zeros((len(d), 6))
            q[~train] = soften(forest(t[:, :width], d.y.to_numpy(), train))
            ans[width] = q
        return pair, ans

    models = dict(pool.map(fit, combinations(range(4), 2)))
    rows = []
    for h in range(4):
        use = f != h
        a = d[use].reset_index(drop=True)
        y = a.y.to_numpy()
        g = a.groupby(["person", "y"]).ngroup().to_numpy()
        w = 1 / np.bincount(g)[g]
        w /= w.sum()
        z = log_rms[use].astype(float)
        z -= w @ z
        z /= np.sqrt(w @ (z ** 2))
        def mean(x, groups):
            return np.bincount(groups, weights=w * x) / np.bincount(groups, weights=w)
        act, both = mean(z, y)[y], mean(z, g)[g]
        parts = [100 * (w @ (v ** 2)) for v in (act, both - act, z - both)]
        np.testing.assert_allclose(sum(parts), 100)
        labels = {}
        for width in (32, 64):
            if width == 64 and saved is not None:
                e = saved[f"E{h}"].astype(float)
            else:
                e = np.zeros((len(d), 6))
                for j in range(4):
                    if j != h:
                        e[f == j] = models[tuple(sorted((h, j)))][width][f == j]
                e = e[use]
            info = pr.teacher_parts(e, a)
            p2, _, ls, _ = pr.projected(info, a, w)
            one, rivals, odds = info
            mass = .5 * pr.balance_mass(odds, g, w, .1 * (1 - 1/6) / .5)[:, None]
            free = (1 - mass) * one + mass * rivals
            # 只改变错类列约束，真类概率逐窗不动。将人设为常数即仅按动作配平。
            action = pr.balance_rivals(free, a.assign(person=0), w)
            np.testing.assert_allclose((one * action).sum(1), (one * p2).sum(1), atol=1e-10, rtol=0)
            np.testing.assert_allclose(pr.balance_rivals(free, a, w), p2, atol=1e-9, rtol=0)
            for q, groups in [(action, y), (p2, g)]:
                assert q.min() > 0 and np.max(abs(q.sum(1)-1)) < 1e-7
                assert max(abs(mean(col, groups)).max() for col in (q - ls).T) < 1e-7
            labels[width] = np.stack([free, action, p2])
        delta = labels[64] - labels[32]
        # 指标是固定 logits 下输入标量所对应的整批目标梯度差，按 LS 目标项定标。
        forces = (w * z) @ delta
        np.testing.assert_allclose(forces[2], (w * (z - both)) @ delta[2], atol=1e-8)
        scale = np.linalg.norm((w * z) @ ls)
        pct = 100 * np.linalg.norm(forces, axis=1) / scale
        rms = np.sqrt((delta ** 2).sum(2) @ w)
        rows.append([*parts, *pct, *rms])
    return pd.DataFrame(rows, columns=(
        "var_action_pct var_person_within_action_pct var_within_group_pct "
        "free_pct_ls action_pct_ls p2_pct_ls free_rms action_rms p2_rms"
    ).split()).rename_axis("fold").reset_index()


def training():
    print("Original single-dataset curves at 1x and 2x")
    path = PROJ / "boundary"
    print(pd.read_csv(path / "checkpoints.csv").query(
        "arm=='P2' and pct in [100,200]")[["ds","pct","fit_acc","F1","held_nll"]].round(4))
    for ds in ("KU","MOT","WISDM","AICOS"):
        v = pd.read_csv(path / "selection" / f"{ds}_validation.csv.gz")
        assert (np.sort(v[["a","b","v","h"]], axis=1) == np.arange(4)).all()
        src = ROOT / ("independent_20261222/results/train.csv" if ds == "AICOS"
                      else f"selection/results/{ds}/train.csv.gz")
        people = pd.read_csv(src).groupby("person").fold
        assert people.nunique().max() == 1 and v.person.map(people.first()).eq(v.v).all()
        expected = pd.read_csv(path / "selection" / f"{ds}_chosen.csv").set_index(["arm","h"])
        choice = v.groupby(["arm","h","steps"]).F1.mean().unstack().idxmax(axis=1)
        assert choice.equals(expected.steps.sort_index())
    m = ROOT / "mixture_20261225/transfer"
    q = pd.read_csv(m / "curves.csv.gz").query("policy=='WM'").copy()
    assert q.groupby(["ds","person"]).h.nunique().max() == 1
    assert (q.split.eq("fit") == ((q.h == q.a) | (q.h == q.b))).all()
    v = q[q.split == "val"].copy()
    v["outer"] = 6 - v.a - v.b - v.h
    assert v[["a","b","h","outer"]].nunique(axis=1).eq(4).all()
    step = v.groupby(["outer","arm","step","ds"]).balanced.mean().groupby(
        ["outer","arm","step"]).mean().unstack()
    chosen = step.ge(step.max(axis=1) - .10, axis=0).idxmax(axis=1)
    expected = pd.read_csv(m / "steps.csv").query("policy=='WM'").set_index(["outer","arm"])
    assert chosen.equals(expected.selected.sort_index())
    keys = ["arm","split","a","b","seed","step"]
    curves = q.groupby(keys + ["ds"])[["balanced","balanced_NLL"]].mean().groupby(keys).mean()
    tail = curves.loc["P6", "balanced"].unstack("step")
    delta = (tail[1800] - tail[1500]).unstack("split")
    print("P6 validation drops / with training gain / total",
          (delta.val < 0).sum(), ((delta.val < 0) & (delta.fit > 0)).sum(), len(delta))
    print("WM fit/val at 1500 and 1800")
    print(curves.groupby(["arm","split","step"]).mean().unstack().loc[:, (slice(None),[1500,1800])].round(4))
    r = pd.read_csv(m / "people.csv.gz").query("policy=='WM'").copy()
    r["ds"] = r.ds.str.split("_").str[0]
    inside = r.ds.isin(["MOT","WISDM"])
    assert (r.loc[inside, "h"] == r.loc[inside, "outer"]).all()
    for name, data in (("held people", r[inside]), ("held environments", r[~inside])):
        print(name, "macro-F1, equal dataset weights")
        print(data.groupby(["mode","arm","ds"]).F1.mean().groupby(["mode","arm"]).mean()
              .unstack().loc[["selected","1800"]].round(4))


if __name__ == "__main__":
    training()
    trees, projections = {}, {}
    with ThreadPoolExecutor(max_workers=4) as workers:
        for ds, d, x, idx, saved in signals():
            ds = "MOT-total" if ds == "MOT" else ds
            print("\n", ds, "fit pool", len(d), "evaluation", len(idx))
            features = teacher_features(x)
            r = np.log(np.sqrt(np.mean(x[:, :, :3] ** 2, axis=(1, 2))))
            trees[ds] = tree_scores(d, features, r, idx, saved, workers)
            projections[ds] = direction(d, features, r, saved, workers)
    # The pilot checks the same two endpoints. Its "class" arm changes the first
    # projection, so it is not the new action-only control on the second projection.
    pilot = pd.read_csv(HERE.parent / "dot/cnn/gradient_dose.csv")
    endpoints = pilot.pivot(index=["condition", "fold"], columns="wrong_target_budget",
                            values="norm_target_difference_forcing_pct_of_ls")
    for key, df in projections.items():
        np.testing.assert_allclose(df[["free_pct_ls", "p2_pct_ls"]],
                                   endpoints.loc[key, ["personclass", "P2"]], atol=1e-5, rtol=0)
    for name, frames in [("trees", trees), ("projection", projections)]:
        out = pd.concat(frames, names=["condition", "row"]).reset_index(level=0).reset_index(drop=True)
        print(out.round(5).to_string(index=False))
        file = HERE / f"{name}.csv"
        if "--export" in sys.argv:
            out.to_csv(file, index=False, float_format="%.10g")
        else:
            pd.testing.assert_frame_equal(pd.read_csv(file), out, check_dtype=False, rtol=1e-7)
