"""Refit a small set in temporary directories. Compare epoch 30 and training logs exactly."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

from targets import HERE, TIERS, PILOT, RESULTS, SEEDS, rebuild, donor_indices
sys.path.insert(0, str(TIERS))
from score import get_data, checkpoint
from train_tiers import fit


def main():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    verdicts = []
    for fold, seed in [(0, SEEDS[0]), (2, SEEDS[1])]:
        train, args = get_data("rlvs_full", fold)
        plan, targets = rebuild(fold)
        np.testing.assert_array_equal(train["clip"], plan.index)
        if fold == 0:
            donor = pd.read_csv(PILOT / "grouped_v2/rlvs_full/0/donors.csv").set_index("clip")
            key = "11231"
            full = donor_indices(plan, donor.loc[plan.index, key], False)
            tier = donor_indices(plan, plan[key], True)
            methods = {"ce": None, "ls": None, "kd": targets["kd"],
                       "shuffle"+key: targets["kd"][full], "tier"+key: targets["kd"][tier]}
        else:
            methods = {"low_exact": targets["low"], "high_exact": targets["high"]}
        for method, margins in methods.items():
            hints = None
            if margins is not None:
                z = torch.tensor(margins, device="cuda", dtype=torch.float32)
                hints = torch.stack([-z/2, z/2], dim=-1)
            if fold == 0:
                ref = checkpoint(fold, "ce" if method == "ls" else method, seed)
                if method == "ls":
                    ref = ref.parent.with_name(f"ls_{seed}") / ref.name
            else:
                ref = HERE / f"hybrid_runs/fits/{fold}/{method}_{seed}/epoch_30.pt"
            with TemporaryDirectory(prefix="rlvs112_replay_") as scratch:
                folder = Path(scratch) / f"{method}_{seed}"
                fit(folder, method if hints is None else "kd", seed, *args, hints, epochs=30, save_epochs=(30,))
                expected, actual = (torch.load(p, map_location="cpu", weights_only=True)
                                    for p in (ref, folder / ref.name))
                assert expected.keys() == actual.keys() and all(torch.equal(v, actual[k]) for k, v in expected.items())
                pd.testing.assert_frame_equal(pd.read_csv(folder / "curves.csv"),
                                              pd.read_csv(ref.parent / "curves.csv").head(30), check_exact=True)
                verdicts.append(dict(fold=fold, seed=seed, method=method, train_clips=len(train),
                                     identical_tensors=len(actual), identical_epochs=30,
                                     reference=ref.relative_to(PILOT).as_posix()))
    pd.DataFrame(verdicts).to_csv(RESULTS / "replayed_models.csv", index=False)


if __name__ == "__main__":
    main()
