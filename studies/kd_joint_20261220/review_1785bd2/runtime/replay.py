"""Replay the archived recipe on local CPU. Never import or execute archive code."""
from contextlib import nullcontext
import os
from pathlib import Path
import sys
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
STUDY = HERE.parents[1]
ROOT = STUDY.parents[1]
CLOUD = ROOT/"archives/IMU_KD_Replication_1785bd2/original"
CAP = STUDY/"motion_kd/capacity"
sys.path.insert(0, str(CAP))
from score_width import data
from train_width import Student, augment, ce, replay_inputs

H, SEED = 0, 9101


def raw_motion(d):
    x = np.empty((len(d), 100, 3), np.float32)
    with ZipFile(ROOT/"data/MotionSense_A_DeviceMotion.zip") as z:
        for (p, y, t), g in d.groupby(["person", "y", "trial"]):
            act = ("dws", "ups", "wlk", "jog", "std", "sit")[y]
            v = pd.read_csv(z.open(f"A_DeviceMotion_data/{act}_{t}/sub_{p}.csv"))
            a = sum(v[[f"{s}.{c}" for c in "xyz"]].to_numpy() for s in ("gravity", "userAcceleration"))
            assert len(a)//100 == len(g)
            np.testing.assert_array_equal(g.start, np.arange(len(g))*100)
            x[g.index] = a[:len(g)*100].reshape(-1, 100, 3)
    return x


def inputs(x, k, steps):
    rng = np.random.default_rng([239, SEED, H])
    ids = np.concatenate([rng.permutation(len(x)) for _ in range((96*steps+len(x)-1)//len(x))])
    ids = torch.from_numpy(ids[:96*steps].reshape(steps, 96))
    torch.manual_seed(101*SEED+H)
    net = Student("motion", k)
    views = torch.empty((steps, 96, 3, 100))
    states = []
    for j, b in enumerate(ids):
        views[j] = augment(x[b])
        states.append(torch.get_rng_state())
        net.drop(torch.ones((96, net.head.in_features)))
    batches, local, saved = replay_inputs(x, H, SEED, steps, k)
    assert torch.equal(ids, batches) and torch.equal(views, local)
    assert torch.equal(torch.stack(states), torch.stack(saved))
    return ids, views, states


def fit(stream, test, k, y, w, q, *, perturb=False):
    ids, views, states = stream
    torch.manual_seed(101*SEED+H)
    net = Student("motion", k)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 600, eta_min=.0003)
    for j, b in enumerate(ids):
        opt.zero_grad(set_to_none=True)
        torch.set_rng_state(states[j])
        # Change the CPU backend for the first update only, keeping the same RNG stream.
        with torch.backends.mkldnn.flags(enabled=False) if perturb and j == 0 else nullcontext():
            z = net(views[j])
            loss = F.cross_entropy(z, y[b], reduction="none")
            if q is not None:
                loss = .5*loss - 2*(q[b]*torch.log_softmax(z/2, 1)).sum(1)
            ((loss*w[b]).sum()/w[b].sum()).backward()
            opt.step()
            lr.step()
        if j == 0:
            first = z.detach(), torch.nn.utils.parameters_to_vector(net.parameters()).detach(), torch.get_rng_state()
    net.eval()
    with torch.no_grad():
        logits = torch.cat([net(v) for v in test.split(512)])
        assert torch.isfinite(logits).all()
    return net.state_dict(), logits.argmax(1).numpy(), first


def check(ds):
    frame, raw, archive, _ = data(ds)
    folder = CLOUD/"data"/("WISDM" if ds == "WISDM" else "")
    d = pd.read_csv(folder/"index.csv.gz")
    pd.testing.assert_frame_equal(frame.drop(columns="view"), d)
    a = raw_motion(d) if ds == "MOT" else raw[:, :, :3].copy()
    np.testing.assert_array_equal(a, raw[:, :, :3])
    a = (a/np.sqrt((a*a).mean((1, 2), keepdims=True))).transpose(0, 2, 1).copy()
    np.testing.assert_array_equal(a, ce.worker_args(d.assign(**{"eval": False}), raw, {})[0])
    use = d.fold.to_numpy() != H
    train = d[use]
    assert set(train.person).isdisjoint(d[~use].person)
    x, test = torch.from_numpy(a[use]), torch.from_numpy(a[~use])
    k, y = d.y.nunique(), torch.from_numpy(train.y.to_numpy().copy())
    w = (1/train.groupby(["person", "y"]).person.transform("size").to_numpy()).astype("float32")
    np.testing.assert_array_equal(w, ce.weights(train.person.to_numpy(), y.numpy(), k).astype("float32"))
    steps = 600 if ds == "WISDM" else 400
    stream = inputs(x, k, steps)
    old = archive/f"fold{H}_{SEED}"
    with np.load(folder/"targets.npz") as targets, np.load(old/"predictions.npz") as local, \
            np.load(CLOUD/f"runs/{ds[0]}_{H}_{SEED}.npz") as cloud:
        for arm in ("CE", "H50", "E50"):
            q = None if arm == "CE" else torch.from_numpy(targets[f"{arm[0]}{H}"].astype(float).astype("float32"))
            args = stream, test, k, y, torch.from_numpy(w), q
            state, pred, first = fit(*args)
            saved = torch.load(old/f"base_{arm}_{steps}.pt", weights_only=True, map_location="cpu")["state"]
            assert state.keys() == saved.keys() and all(torch.equal(v, saved[key]) for key, v in state.items())
            np.testing.assert_array_equal(pred, local["common_base_"+arm])
            _, alt, changed = fit(*args, perturb=True)
            assert torch.equal(first[2], changed[2]) and torch.backends.mkldnn.enabled
            other = cloud[arm].argmax(1)
            row = [ds, H, SEED, arm, steps, len(test), len(state), int((pred != local["common_base_"+arm]).sum()),
                   int((pred != other).sum()), int((pred != alt).sum()), int((alt != other).sum()),
                   (first[0]-changed[0]).abs().max().item(), (first[1]-changed[1]).abs().max().item()]
            print(*row, flush=True)
            yield row


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.backends.mkldnn.enabled
    assert (CLOUD/"model.py").read_text().strip() == (STUDY/"base_ce/model.py").read_text().strip()
    cloud = (CLOUD/"prepare.py").read_text().split("ACT = ")[1].split("if __name__")[0].strip()
    local = (CAP/"wisdm.py").read_text().split("ACT = ")[1].split("if __name__")[0].strip()
    assert cloud.replace('"raw/wisdm-dataset.zip"', 'pools.ROOT.parents[1]/"data"/"WISDM_507.zip"') == local
    rows = [row for ds in ("MOT", "WISDM") for row in check(ds)]
    cols = "dataset fold seed arm steps n equal_state_tensors replay_vs_local replay_vs_cloud replay_vs_alt alt_vs_cloud"
    pd.DataFrame(rows, columns=(cols+" step1_max_logit_diff step1_max_parameter_diff").split()).to_csv(
        HERE/"results.csv", index=False)
