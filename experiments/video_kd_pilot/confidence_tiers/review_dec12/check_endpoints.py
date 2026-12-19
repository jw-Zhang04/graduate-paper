"""Read 72 locked checkpoints and verify the actual development logits. No fitting."""
import os
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score, roc_auc_score

from targets import HERE, PILOT, TIERS, RESULTS, SEEDS

sys.path.insert(0, str(TIERS))
from score import OUT, get_data, network, predict, refresh_bn


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    dev = pd.read_csv(OUT / "manifest.csv").query("dataset=='rlvs_full' and fold >= 0")
    old = pd.read_csv(TIERS / "predictions.csv.gz").query("source=='rlvs_dev' and method in ['ce','kd']")
    data = pd.concat([old, pd.read_csv(TIERS / "mean_target/predictions.csv.gz"),
                     pd.read_csv(HERE / "hybrid_runs/predictions.csv.gz")])
    keys = ["clip", "label", "group", "fold", "seed", "method"]
    assert len(data) == 5 * 2772 and not data.duplicated(keys).any()
    old = data.set_index(keys)
    roots = dict(ce=PILOT / "epoch_threshold_review", ls=PILOT / "epoch_threshold_review",
                 kd=PILOT / "pretrained_teacher", mean=TIERS / "mean_target",
                 low_exact=HERE / "hybrid_runs", high_exact=HERE / "hybrid_runs")
    records, ls = [], []
    for fold in range(4):
        train, (x, _, test, y) = get_data("rlvs_full", fold)
        val = dev.loc[dev.fold.eq(fold), keys[:4]]
        assert set(train.group).isdisjoint(val.group)
        np.testing.assert_array_equal(y, val.label)
        for method, root in roots.items():
            for seed in SEEDS:
                path = root / "fits" / str(fold) / f"{method}_{seed}"
                model = refresh_bn(network(path, "epoch_30.pt"), x)
                logits = predict(model, test).double()
                p = logits.softmax(1)[:, 1].numpy()
                margin = (logits[:, 1] - logits[:, 0]).numpy()
                frame = val.assign(seed=seed, method=method, margin=margin, p=p)
                auc, f1 = roc_auc_score(y, p), f1_score(y, p > .5, average="macro")
                nll = np.logaddexp(0, -(2 * y.numpy() - 1) * margin).mean()
                if method == "ls":
                    row = pd.read_csv(path / "development.csv").set_index("epoch").loc[30]
                    np.testing.assert_allclose([auc, f1], [row.auc, row.val_f1], rtol=0, atol=1e-12)
                    np.testing.assert_allclose(nll, row.val_nll, rtol=0, atol=1e-6)
                    ls.append(frame)
                else:
                    ref = old.loc[frame.set_index(keys).index]
                    np.testing.assert_allclose(p, ref.p, rtol=0, atol=2e-15)
                    np.testing.assert_allclose(margin, ref.margin, rtol=0, atol=1e-12)
                if method == "kd" and fold == 0 and seed == SEEDS[0]:
                    torch.save(model.cpu().state_dict(), RESULTS / "kd_f0_train_bn.pt")
                records.append(dict(fold=fold, seed=seed, method=method, clips=len(val), auc=auc,
                                    f1_pp=100*f1, nll=nll, checked_against="epoch_log" if method=="ls" else "clip_logits"))
        print(f"Fold {fold} verified", flush=True)
    pd.concat(ls).to_csv(RESULTS / "ls_predictions.csv.gz", index=False)
    pd.DataFrame(records).to_csv(RESULTS / "checked_endpoints.csv", index=False)


if __name__ == "__main__":
    main()
