"""Score saved out-of-training predictions without refitting or reading images."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import log_softmax, softmax
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent/"results"


def conditional(z, y):
    # Exclude the correct label before normalizing, removing its mass as a confound.
    v = z.astype(float)/2
    v[np.arange(len(y)), y] = -np.inf
    p = softmax(v, axis=-1)
    for label in np.unique(y):
        ix = y == label
        p[ix] -= p[ix].mean(axis=0)
    return p/np.linalg.norm(p)


def main():
    curves = pd.read_csv(OUT/"curves.csv").set_index(["seed", "method", "epoch"])
    with np.load(OUT/"predictions.npz") as data:
        seeds, methods = data["seeds"], data["methods"]
        teacher, logits, y = data["teacher_logits"], data["logits"], data["labels"]
    assert logits.shape == (3, 4, 10000, 10)
    np.testing.assert_array_equal(np.bincount(y), np.repeat(1000, 10))
    reference = conditional(teacher, y)
    records, pairs = [], []

    def report(z, seed, arm):
        pred = z.argmax(1)
        acc = 100*(pred == y).mean()
        nll = -log_softmax(z.astype(float), axis=-1)[np.arange(len(y)), y].mean()
        end = curves.loc[seed, arm, 10]
        np.testing.assert_allclose([acc, nll], end[["test_accuracy","test_nll"]], atol=1e-6, rtol=0)
        late = end - curves.loc[seed, arm, 5]
        f1 = 100*f1_score(y, pred, average="macro")
        cos = np.sum(conditional(z, y)*reference)
        records.append(dict(seed=seed, method=arm, accuracy=acc, macro_f1=f1,
                            nll=nll, conditional_cos=cos, train_nll_delta=late.train_nll,
                            test_nll_delta=late.test_nll, test_accuracy_delta=late.test_accuracy))
        return np.array([acc, f1, nll, cos]), pred

    report(teacher, 42, "teacher")
    for seed, group in zip(seeds, logits):
        scores = {arm: report(z, seed, arm) for arm, z in zip(methods, group)}
        e, full = scores["E"]
        for base in ("CE", "D", "H"):
            b, ref = scores[base]
            acc, f1, nll, cos = e-b
            fixed = ((ref != y) & (full == y)).sum()
            lost = ((ref == y) & (full != y)).sum()
            np.testing.assert_allclose(acc, 100*(fixed-lost)/len(y), atol=1e-10)
            pairs.append(dict(seed=seed, contrast="E-"+base, accuracy=acc, macro_f1=f1,
                              nll=nll, conditional_cos=cos, fixed=fixed, lost=lost,
                              unchanged=(ref == full).sum()))
    for filename, values, key in [("scores", records, "method"), ("effects", pairs, "contrast")]:
        frame = pd.DataFrame(values)
        frame.to_csv(OUT/(filename+".csv"), index=False)
        print(frame.round(5).to_string(index=False))
        print(frame.drop(columns="seed").groupby(key).mean().round(5).to_string())


if __name__ == "__main__":
    main()
