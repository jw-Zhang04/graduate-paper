"""One development-only, support-constrained participant split. See support_protocol.md."""
import numpy as np
import pandas as pd
from design import ROOT, FOLDS, K

def assign(dev):
    rng = np.random.default_rng(20261213)
    subject = dev[["person", "platform"]].drop_duplicates().sort_values("person")
    assert len(subject) == subject.person.nunique() == 50
    by_platform = [g.person.to_numpy() for _, g in subject.groupby("platform")]
    label_sets = [g.person.unique() for _, g in dev.groupby("class_id")]
    assert len(label_sets) == K
    for trial in range(1, 100001):
        perm = np.concatenate([rng.permutation(ids) for ids in by_platform])
        folds = np.zeros(int(perm.max())+1, int) - 1
        folds[perm] = np.arange(len(perm)) % len(FOLDS)
        if all(len(np.unique(folds[ids])) >= min(3, len(ids)) for ids in label_sets):
            return folds, trial
    raise RuntimeError("No feasible split in the fixed search budget")


if __name__ == "__main__":
    target = ROOT / "balanced"
    target.mkdir(exist_ok=True)
    records = pd.read_csv(ROOT / "records.csv")
    folds, trial = assign(records[records.part == "dev"])
    records["fold"] = folds[records.person]
    assert (records.fold >= 0).all()
    if (target / "records.csv").exists():
        pd.testing.assert_frame_equal(records, pd.read_csv(target / "records.csv"), check_dtype=False, check_exact=True)
    else:
        records.to_csv(target / "records.csv", index=False)
    subject = records.drop_duplicates("person")
    support = pd.crosstab(subject.fold, subject.platform)
    assert (support.sum(axis=1) == 10).all()
    assert ((support.max() - support.min()) <= 1).all()
    labels = records.drop_duplicates("group")
    print("First eligible split at trial", trial)
    print(support)
    train_classes = [labels[labels.fold != f].class_id.nunique() for f in FOLDS]
    assert train_classes == [K]*5
    print("Training classes", train_classes)
    pd.crosstab(labels.label, labels.fold).to_csv(target / "class_support.csv")
    support.to_csv(target / "platform_support.csv")
