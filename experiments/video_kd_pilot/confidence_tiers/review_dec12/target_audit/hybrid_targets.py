"""Verify two complementary hybrid target plans on CPU. No training by default.

With --train, call the existing CUDA backend only after verifying both original
controls on fold 0, seed 20261121. Use a new --runs path for each experiment.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.special import expit, logit


ARMS = ("low_exact", "high_exact")
SEEDS_LOCKED = (20261121, 20261122, 20261123)
KEYS = ["clip", "label", "group", "clip_fold", "tier"]
VIEWS = ("raw", "flip")


def plan_fold(root, fold, train, out):
    # Reuse the same CSV reader and floating point operations as the two
    # original training scripts. In particular, the mean is taken on the
    # positive-class probability scale, independently for each orientation.
    src = pd.read_csv(root / "mappings" / f"fold{fold}.csv")
    mean_src = pd.read_csv(root / "mean_target" / f"targets_fold{fold}.csv")
    np.testing.assert_array_equal(src[KEYS], mean_src[KEYS])
    np.testing.assert_array_equal(src[KEYS[:-1]], train[["clip", "label", "group", "fold"]])
    exact = src[list(VIEWS)].to_numpy()
    q = expit(exact / 2.)
    true_p = expit((2 * src.label.to_numpy()[:, None] - 1) * exact / 2.).mean(axis=1)
    np.testing.assert_allclose(true_p, src.true_p_T2, atol=1e-14, rtol=0)
    tiers = np.zeros(len(src), dtype=int)
    for label in [0, 1]:
        idx = np.flatnonzero(src.label.eq(label))
        ranked = idx[np.argsort(true_p[idx], kind="stable")]
        tiers[ranked[len(ranked)//2:]] = 1
    np.testing.assert_array_equal(tiers, src.tier)

    pooled = np.empty_like(q)
    cells = src.groupby(["label", "tier"]).indices.values()
    for ids in cells:
        assert len(ids) >= 2
        np.testing.assert_equal(mean_src.donors.to_numpy()[ids], len(ids) - 1)
        pooled[ids] = (q[ids].sum(axis=0) - q[ids]) / (len(ids) - 1)
    np.testing.assert_allclose(pooled, mean_src[["raw_p_T2", "flip_p_T2"]], atol=1e-14, rtol=0)
    mean = 2 * logit(pooled)
    assert np.isfinite(mean).all()
    table = src[KEYS].copy()
    for idx, arm in enumerate(ARMS):
        selected = np.where((tiers == idx)[:, None], exact, mean)
        table[[f"{arm}_{view}" for view in VIEWS]] = selected

    # Store margins, sufficient to construct logits [-margin/2, +margin/2].
    path = out / f"hybrid_fold{fold}.csv"
    if not path.exists():
        table.to_csv(path, index=False, float_format="%.17g")
    reread = pd.read_csv(path, float_precision="round_trip")
    np.testing.assert_array_equal(reread[KEYS], src[KEYS])
    arrays = {"kd": exact, "mean": mean}
    for idx, arm in enumerate(ARMS):
        actual = reread[[f"{arm}_{view}" for view in VIEWS]].to_numpy()
        np.testing.assert_array_equal(actual[tiers == idx].astype("f4"), exact[tiers == idx].astype("f4"))
        np.testing.assert_array_equal(actual[tiers != idx].astype("f4"), mean[tiers != idx].astype("f4"))
        for ids in cells:
            np.testing.assert_allclose(expit(actual[ids]/2.).mean(0), q[ids].mean(0), atol=1e-14, rtol=0)
        arrays[arm] = actual
    residual = expit(arrays[ARMS[0]]/2.) + expit(arrays[ARMS[1]]/2.) - (q + pooled)
    np.testing.assert_allclose(residual, 0., atol=1e-14, rtol=0)
    report = dict(fold=fold, training_memberships=len(src), low_exact_memberships=int((tiers == 0).sum()),
                  high_exact_memberships=int((tiers == 1).sum()), max_abs_probability_identity_error=float(np.abs(residual).max()),
                  float32_target_margins_verified=True)
    return arrays, report


def train_cuda(root, dev, plans, runs):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.path.insert(0, str(root))
    import torch
    from score import SEEDS, get_data, network, predict, refresh_bn
    from train_tiers import CONFIG, EPOCH, fit
    if not torch.cuda.is_available():
        raise RuntimeError("The reference trainer requires CUDA")
    assert tuple(SEEDS) == SEEDS_LOCKED and EPOCH == 30
    assert CONFIG["kd_temperature"] == 2 and CONFIG["kd_lambda_teacher_weight"] == .5
    assert CONFIG["kl_reduction"] == "batchmean" and CONFIG["kd_temperature_squared"]
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    runs.mkdir(parents=True, exist_ok=False)
    endpoint = f"epoch_{EPOCH}.pt"

    def make_hints(array):
        margin = torch.tensor(array, dtype=torch.float32, device="cuda")
        return torch.stack([-margin/2, margin/2], dim=-1)

    def replay_anchor(args, name, archive):
        seed = SEEDS[0]
        with TemporaryDirectory(prefix="rlvs_anchor_") as scratch:
            folder = Path(scratch) / f"{name}_{seed}"
            fit(folder, "kd", seed, *args, make_hints(plans[0][name]), epochs=EPOCH, save_epochs=(EPOCH,))
            new = torch.load(folder/endpoint, map_location="cpu", weights_only=True)
            curve = pd.read_csv(folder/"curves.csv")
        ref = torch.load(archive/endpoint, map_location="cpu", weights_only=True)
        assert ref.keys() == new.keys()
        different = [k for k in ref if not torch.equal(ref[k], new[k])]
        same = curve.equals(pd.read_csv(archive/"curves.csv").iloc[:EPOCH])
        record = dict(method=name, fold=0, seed=seed, epoch=EPOCH, differing_tensors=different,
                      all_30_curves_equal=same, reference=str(archive.relative_to(root.parent)/endpoint))
        (runs/f"anchor_{name}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        if different or not same:
            raise RuntimeError(f"Failed {name} replay. Refit both controls on a common backend before comparing arms.")

    predictions, log = [], []
    for fold in range(4):
        rows, args = get_data("rlvs_full", fold)
        np.testing.assert_array_equal(rows["clip"], dev.loc[dev.fold.ne(fold), "clip"])
        val = dev.loc[dev.fold.eq(fold), ["clip", "group", "label", "fold"]]
        np.testing.assert_array_equal(val.label, args[3])
        if fold == 0:
            replay_anchor(args, "kd", root.parent/"pretrained_teacher/fits/0"/f"kd_{SEEDS[0]}")
            replay_anchor(args, "mean", root/"mean_target/fits/0"/f"mean_{SEEDS[0]}")
        for method in ARMS:
            hints = make_hints(plans[fold][method])
            for seed in SEEDS:
                folder = runs/"fits"/str(fold)/f"{method}_{seed}"
                fit(folder, "kd", seed, *args, hints, epochs=EPOCH, save_epochs=(EPOCH,))
                model = refresh_bn(network(folder, endpoint), args[0])
                assert sum(p.numel() for p in model.parameters()) == 19258
                logits = predict(model, args[2]).double()
                predictions.append(val.assign(seed=seed, method=method, p=logits.softmax(1)[:,1].numpy(),
                                              margin=(logits[:,1]-logits[:,0]).numpy()))
                log.append(dict(fold=fold, seed=seed, method=method, train_clips=len(rows), val_clips=len(val),
                                checkpoint=(folder/endpoint).relative_to(runs).as_posix()))
    data = pd.concat(predictions, ignore_index=True)
    assert len(log) == 24 and len(data) == 5544 and not data.duplicated(["clip", "seed", "method"]).any()
    assert np.isfinite(data[["p", "margin"]]).all().all()
    data.to_csv(runs/"predictions.csv.gz", index=False)
    pd.DataFrame(log).to_csv(runs/"runs.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="Directory for verified CSV plans")
    parser.add_argument("--train", action="store_true", help="Explicitly start the CUDA experiment")
    parser.add_argument("--runs", type=Path, help="New directory, required with --train")
    args = parser.parse_args()
    if args.train != (args.runs is not None):
        parser.error("Use --train and --runs together or omit both")
    if not __debug__:
        parser.error("Assertions must be active. Run without -O.")
    root = args.repo.resolve()/"experiments/video_kd_pilot/confidence_tiers"
    dev = pd.read_csv(root.parent/"grouped_v2/manifest.csv").query("dataset=='rlvs_full' and fold>=0")
    assert len(dev) == 924 and dev["clip"].is_unique and dev.group.nunique() == 80
    assert dev.groupby("group").fold.nunique().eq(1).all() and set(dev.fold) == set(range(4))
    args.out.mkdir(exist_ok=True, parents=True)
    plans, records = {}, []
    for fold in range(4):
        plans[fold], report = plan_fold(root, fold, dev[dev.fold.ne(fold)], args.out)
        records.append(report)
    report = dict(status="CPU target checks only", folds=records)
    (args.out/"hybrid_cpu_checks.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report, flush=True)
    if args.train:
        train_cuda(root, dev, plans, args.runs)


if __name__ == "__main__":
    main()
