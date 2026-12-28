"""Paired reanalysis of archived MotionSense and WISDM scores. No retraining."""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "motion_kd/capacity/results"


def summarize(data, view, n):
    df = data.loc[data.view == view]
    assert df.person.nunique() == n and df.groupby("person").fold.nunique().eq(1).all()
    assert df.groupby(["fold", "stop"]).step.nunique().eq(1).all()
    assert df.groupby("person").n.nunique().eq(1).all()
    draws = np.random.default_rng(20261222).multinomial(n, np.full(n, 1/n), size=20000) / n
    for stop in ("common", "late"):
        f = df[df.stop == stop].pivot(index=["fold", "person", "seed"], columns=["width", "arm"], values="F1")
        assert f.shape == (n*6, 3*7) and np.isfinite(f).all().all()
        assert f.groupby(level="seed").size().eq(n).all() and f.index.unique("fold").size == 4
        for dose in ("25", "50"):
            parts = {}
            for w in ("small", "base", "wide"):
                d, h, e = (f[w, arm+dose] for arm in "DHE")
                parts[w] = pd.DataFrame({"D-CE": d-f[w,"CE"], "H-D": h-d, "E-H": e-h,
                                         "E-D": e-d, "E-CE": e-f[w,"CE"]})
            for ref in ("base", "small"):
                diff = parts["wide"] - parts[ref]
                np.testing.assert_allclose(diff["E-CE"], diff[["D-CE", "H-D", "E-H"]].sum(axis=1), atol=1e-12)
                per = diff.groupby(level="person").mean()
                low, high = np.quantile(draws @ per.values, [.025, .975], axis=0)
                seeds = (diff.groupby(level="seed").mean() > 0).sum()
                omitted = pd.DataFrame([diff.drop(k, level="fold").mean() for k in diff.index.unique("fold")])
                for j, term in enumerate(per):
                    yield (view, stop, dose, term, ref, parts[ref][term].mean(), parts["wide"][term].mean(),
                           per[term].mean(), low[j], high[j], seeds[term], omitted[term].min(), omitted[term].max())


if __name__ == "__main__":
    mot = pd.read_csv(SOURCE / "scores.csv.gz")
    wisdm = pd.read_csv(SOURCE / "WISDM/scores.csv.gz")
    rows = [*summarize(mot, "index", 24), *summarize(mot, "other", 24), *summarize(wisdm, "external", 48)]
    cols = "view stop dose contrast ref ref_effect wide_effect interaction lo hi positive_seeds omit_min omit_max"
    pd.DataFrame(rows, columns=cols.split()).to_csv(HERE / "width.csv", index=False, float_format="%.6f")
