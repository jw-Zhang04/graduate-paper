"""How much target distortion comes from the median split? Training-side calculations only."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "results"


def split_loss(q, k):
    # One pair of centroids per label. Both views of each clip travel together.
    cells = [q[:k], q[k:]]
    var = [np.square(x - x.mean(axis=0)).sum() for x in cells]
    # Sum of squared deviations over both views, for common and leave-one-out means.
    return sum(var), sum(s * (len(x) / (len(x) - 1))**2 for x, s in zip(cells, var))


def main():
    OUT.mkdir(exist_ok=True)
    records, centers = [], []
    for fold in range(4):
        table = pd.read_csv(ROOT / f"mappings/fold{fold}.csv")
        old = pd.read_csv(ROOT / f"mean_target/targets_fold{fold}.csv").set_index("clip")
        assert table["clip"].is_unique and table.clip_fold.ne(fold).all()
        assert set(table["clip"]) == set(old.index)
        for label, t in table.groupby("label"):
            t = t.sort_values(["true_p_T2", "clip"])
            q = expit(t[["raw", "flip"]].to_numpy() / 2)
            conf = q.mean(axis=1) if label else 1 - q.mean(axis=1)
            np.testing.assert_allclose(conf, t.true_p_T2, atol=1e-14, rtol=0)
            n = len(t)
            np.testing.assert_array_equal(t.tier, (np.arange(n) >= n // 2).astype(int))
            cuts = [k for k in range(2, n-1) if conf[k-1] < conf[k]]
            tests = {"median": n//2, "quarter": n//4, "min_sse": min(cuts, key=lambda k: split_loss(q, k)[0])}
            for rule, k in tests.items():
                assert k in cuts
                loss, loo = split_loss(q, k)
                cut = (conf[k-1] + conf[k]) / 2
                assert (conf < cut).sum() == k
                if rule == "median":
                    ref = old.loc[t["clip"], ["raw_p_T2", "flip_p_T2"]].to_numpy()
                    np.testing.assert_allclose(np.square(q - ref).sum(), loo, atol=1e-12, rtol=0)
                records.append(dict(fold=fold, label=label, rule=rule, n=n, low=k, share=k/n,
                                    cutoff=cut, sse=loss, loo_sse=loo))
                for tier, x in enumerate((q[:k], q[k:])):
                    raw, flip = x.mean(axis=0)
                    centers.append(dict(fold=fold, label=label, rule=rule, threshold_true_p_T2=cut,
                                        tier=tier, count=len(x), raw_positive_T2=raw, flip_positive_T2=flip))
    r = pd.DataFrame(records)
    assert r.query("rule=='median'").n.sum() == 2772
    for col in ("sse", "loo_sse"):
        r[col + "_drop_frac"] = 1 - r[col] / r.groupby(["fold", "label"])[col].transform("first")
    r.to_csv(OUT / "resolution_by_class.csv", index=False)
    pd.DataFrame(centers).to_csv(OUT / "prototypes.csv", index=False)
    total = r.groupby("rule")[["n", "low", "sse", "loo_sse"]].sum()
    for col in ("sse", "loo_sse"):
        total[col + "_drop_frac"] = 1 - total[col] / total.loc["median", col]
    total.to_csv(OUT / "resolution_totals.csv")
    print(total.to_string())


if __name__ == "__main__":
    main()
