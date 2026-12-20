"""Paired re-training. One immutable record per completed run, with local replay data."""
import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from source_audit import P, DATA, LOCAL, RESULTS, development
from partitions import SCHEMES, SEEDS, OLD, GRID, T, split_indices, coded_targets

sys.path.insert(0, str(T))
from score import refresh_bn, predict
from train import Model, seed_all, loss_terms
from run_cnn import CONFIG

MAIN = ("ce", "kd")
STAGES = ("replay", "primary", "inner", "tail", "drop", "precision", "mechanism", "cross", "hybrid")
STORAGE = LOCAL / "fits"


def configure():
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    assert torch.cuda.is_bf16_supported()
    assert CONFIG["kd_temperature"] == 2 and CONFIG["kd_lambda_teacher_weight"] == .5


def batch_sizes(n, even_tail):
    counts = [32] * (n // 32)
    if n % 32:
        counts.append(n % 32)
        if even_tail and counts[-1] < 16:
            last = sum(counts[-2:])
            counts[-2:] = [(last + 1)//2, last//2]
    assert len(counts) == (n+31)//32 and sum(counts) == n
    return counts


def fold_data(d, table, hints, pixels, s, f, inner=False):
    tr, va = split_indices(d, table, s, f, inner)
    sub = hints[(hints.scheme == s) & (hints.fold == f) & (hints.inner == inner)]
    assert np.array_equal(sub.row, tr)
    m = sub[["raw", "flip"]].to_numpy()
    if inner or s in ("K", "L"):
        targets = dict(kd=m)
    else:
        targets = coded_targets(s, f, d.iloc[tr], m)
        if "loo_raw" in sub:
            targets["loo"] = sub[["loo_raw", "loo_flip"]].to_numpy()
    tensors = {"ce": None}
    for name, margin in targets.items():
        assert np.isfinite(margin).all()
        z = torch.tensor(margin, device="cuda", dtype=torch.float32)
        tensors[name] = torch.stack([-z/2, z/2], dim=-1)
    return student_inputs(d, pixels, tr, va, tensors)


def student_inputs(d, pixels, tr, va, tensors):
    def arrays(ids):
        part = d.iloc[ids]
        return torch.from_numpy(pixels[part["index"].to_numpy()]).cuda(), torch.tensor(part.label.to_numpy(), device="cuda")
    x, y = arrays(tr)
    v, vy = arrays(va)
    return dict(tr=tr, va=va, x=x, y=y, v=v, vy=vy, hints=tensors)


def old_dir(f, seed, name):
    if name == "ce":
        root = P / "epoch_threshold_review"
    elif name.startswith("tier"):
        root = T
    elif name == "mean":
        root = T / "mean_target"
    elif name in ("low", "high"):
        root = T / "review_dec12/hybrid_runs"
        name += "_exact"
    else:
        root = P / "pretrained_teacher"
    return root / "fits" / str(f) / f"{name}_{seed}"


def margin(logits):
    return (logits[:, 1].double()-logits[:, 0].double()).cpu().numpy()


@torch.inference_mode()
def refresh_float32(model, train):
    """Use only float32 forward ops for a strict precision sensitivity."""
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
    model.eval()
    for i, layer in enumerate(model.features):
        if not isinstance(layer, torch.nn.BatchNorm3d):
            continue
        total = torch.zeros_like(layer.running_mean, dtype=torch.float64)
        sq = torch.zeros_like(total)
        n = 0
        prefix = model.features[:i]
        for batch in train.split(32):
            for x in (batch, batch.flip([3])):
                z = prefix(x.permute(0,4,1,2,3).float().mul_(1/127.5).sub_(1))
                total += z.sum((0,2,3,4)).double()
                sq += z.square().sum((0,2,3,4)).double()
                n += z.numel()//z.shape[1]
        mean = total/n
        layer.running_mean.copy_(mean)
        layer.running_var.copy_((sq/n-mean.square()).clamp_min(0))
    return model


@torch.inference_mode()
def predict_variable(model, frames):
    """Same forward path as the original predict, whose shape check requires 8 frames."""
    assert frames.is_cuda and frames.dtype==torch.uint8 and frames.shape[1] in (8,16)
    assert frames.shape[2:]==(64,64,3)
    model.eval()
    with torch.autocast("cuda",dtype=torch.bfloat16):
        return torch.cat([model(batch).float() for batch in frames.split(32)]).cpu()


@torch.inference_mode()
def evaluate(model, train, val, inner, strict=False):
    # Do not feed calibrated BN buffers back to the training loop.
    out = {}
    if strict:
        def fp32(net, x):
            net.eval()
            return margin(torch.cat([net(b) for b in x.split(32)]))
        out["raw"] = fp32(model, val)
        fixed = refresh_float32(copy.deepcopy(model), train)
        out["val"] = fp32(fixed, val)
        out["train"] = fp32(fixed, train)
        return out
    infer = predict_variable if train.shape[1]==16 else predict
    if not inner:
        out["raw"] = margin(infer(model, val))
    fixed = refresh_bn(copy.deepcopy(model), train)
    out["val"] = margin(infer(fixed, val))
    out["train"] = margin(infer(fixed, train))
    if not inner:
        out["float_eval"] = margin(torch.cat([fixed(b) for b in val.split(32)]))
    return out


def path_for(stage, s, f, seed, name, order_seed):
    return STORAGE / stage / f"{s}{f}" / f"{name}_{seed}_{order_seed}"


def fit(stage, s, f, seed, name, order_seed, data, *, width=8, hint=None, jitter=False):
    folder = path_for(stage, s, f, seed, name, order_seed)
    target = hint or name
    if stage != "stress":
        assert width == 8 and hint is None and not jitter
    if name in ("shuffle", "tier"):
        target += str(11231 + (seed % 100 - 1) % 3)
    counts = batch_sizes(len(data["tr"]), stage == "tail")
    params = dict(stage=stage, scheme=s, fold=f, seed=seed, arm=name, order=order_seed, target=target,
                  train=len(data["tr"]), val=len(data["va"]), batches=counts, grid=list(GRID),
                  bf16=stage not in ("precision", "strict"), dropout=.2 if stage == "drop" else 0.)
    if stage == "stress":
        params.update(width=width, jitter=jitter, parameters=270*width**2+247*width+2)
        if name in ("drop_ce","drop_kd"):
            params["dropout"]=.2
    if stage in ("dense16","repeat16"):
        assert data["x"].shape[1]==data["v"].shape[1]==16
        params.update(frames=16)
    else:
        assert data["x"].shape[1]==data["v"].shape[1]==8
    done = folder / "record.json"
    if done.exists():
        result = json.loads(done.read_text(encoding="utf-8"))
        assert result["config"] == params and (folder/"outputs.npz").exists()
        with np.load(folder/"outputs.npz") as arrays:
            for k in ("tr", "va"):
                np.testing.assert_array_equal(arrays[k], data[k])
        assert (folder/"states.pt").exists()
        return result
    folder.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    model = Model(width).to(device="cuda", memory_format=torch.channels_last_3d)
    assert sum(p.numel() for p in model.parameters()) == params.get("parameters",19258)
    if params["dropout"]:
        model.head.register_forward_pre_hook(lambda layer, args: (F.dropout(args[0], params["dropout"], layer.training),))
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    rng = np.random.default_rng(order_seed + 10000)
    x, y, v, soft = data["x"], data["y"], data["v"], data["hints"][target]
    temporal = stage in ("fixed_time", "jitter") or jitter
    time_rng = np.random.default_rng(seed+50000)
    images = x
    losses, trace, scores = [], [], {}
    states = {}
    checked = []
    start = time.monotonic()
    for e in range(1, max(GRID)+1):
        model.train()
        if temporal and (e==1 or stage=="jitter" or jitter):
            draw = torch.from_numpy(time_rng.random((len(y),8))).cuda()[:,:,None,None,None]
            offsets = data["offsets"]
            images = torch.where(draw<.25, offsets[:,::2], torch.where(draw>=.75, offsets[:,1::2], x))
        order = torch.from_numpy(rng.permutation(len(y))).cuda()
        flip = torch.from_numpy(rng.random(len(y)) < .5).cuda()
        for idx in order.split(counts):
            mask, batch = flip[idx], images[idx]
            batch = torch.where(mask[:, None, None, None, None], batch.flip([3]), batch)
            q = soft[idx, mask.long()] if soft is not None else None
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=params["bf16"]):
                z = model(batch)
            method = "ls" if target == "ls" else "ce" if q is None else "kd_ce"
            loss = loss_terms(z.float(), y[idx], method, q)[0]
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            if stage in ("stress", "aligned", "repeat16", "dense16", "loo_more", "loo_test", "inner_loo") or (stage in ("primary", "replay", "tail", "mechanism", "purge", "strict", "fixed_time", "jitter") and name in ("ce", "kd", "loo")):
                trace.append(z.detach().float())
        if e not in GRID:
            continue
        if stage in ("replay", "primary") or e in (15, 30):
            states[e] = {k:t.detach().cpu().clone() for k, t in model.state_dict().items()}
        if stage == "replay" and (name in MAIN or e == 30):
            ref = torch.load(old_dir(f, seed, target) / f"epoch_{e}.pt", weights_only=True, map_location="cpu")
            changed = [k for k in ref if not torch.equal(ref[k], states[e][k])]
            if changed:
                raise RuntimeError(f"Replay differs for {s}{f} {seed} {name} epoch {e}: {changed}")
            checked.append(e)
        record = evaluate(model, x, v, stage == "inner", stage == "strict")
        for key, value in record.items():
            scores.setdefault(key, []).append(value)
    results = {k:np.stack(rows) for k, rows in scores.items()}
    results["loss"] = torch.stack(losses).cpu().numpy().reshape(max(GRID), -1)
    if trace:
        results["trace"] = margin(torch.cat(trace)).reshape(max(GRID), len(y))
    if stage == "jitter":
        baseline = path_for("fixed_time",s,f,seed,name,order_seed)
        with np.load(baseline/"outputs.npz") as a:
            for k in ("loss","trace"):
                np.testing.assert_array_equal(a[k][0],results[k][0])
            assert not np.array_equal(a["trace"][1],results["trace"][1])
    assert all(np.isfinite(v).all() for v in results.values())
    np.savez_compressed(folder/"outputs.npz", tr=data["tr"], va=data["va"], **results)
    torch.save(states, folder/"states.pt")
    result = dict(config=params, checked=checked, seconds=round(time.monotonic()-start, 3))
    temp = folder / "record.tmp"
    temp.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    temp.replace(done)
    return result


def jobs(stage, d, table):
    schemes = "A" if stage in ("replay", "precision", "cross") else SCHEMES
    seeds = OLD if stage == "replay" else (SEEDS if stage == "primary" else SEEDS[:6])
    for s in schemes:
        for f in range(4):
            n = int((table[s] != f).sum())
            if stage == "tail" and batch_sizes(n, True) == batch_sizes(n, False):
                continue
            for seed in seeds:
                names = MAIN
                if stage == "mechanism":
                    names = ("hard", "shuffle", "tier", "mean", "loo")
                if stage == "hybrid":
                    names = ("low", "high")
                if stage == "replay" and seed == OLD[1] and f == 2:
                    names = (*MAIN, "shuffle", "tier", "mean", "low", "high")
                if stage == "cross" and seed not in SEEDS[:4]:
                    continue
                orders = [i for i in SEEDS[:4] if i != seed] if stage == "cross" else [seed]
                for order in orders:
                    for name in names:
                        yield stage, s, f, seed, name, order


def run(stages):
    configure()
    d = development()
    table = pd.read_csv(RESULTS/"partitions.csv")
    assert np.array_equal(table["clip"], d["clip"])
    hints = pd.read_csv(RESULTS/"hints.csv.gz", float_precision="round_trip")
    pixels = np.load(DATA/"rlvs_full_rgb.npy", mmap_mode="r")
    for stage in stages:
        tasks = list(jobs(stage, d, table))
        print("start", stage, len(tasks), time.ctime(), flush=True)
        last = None
        receipts = []
        for k, task in enumerate(tasks, 1):
            s, f = task[1:3]
            if last != (s, f):
                data = fold_data(d, table, hints, pixels, s, f, stage == "inner")
                last = s, f
            result = fit(*task, data)
            receipts.append({**result["config"], "checked":result["checked"], "seconds":result["seconds"]})
            if k == 1 or k % 12 == 0 or k == len(tasks):
                print(stage, k, "/", len(tasks), *task[1:5], result["seconds"], time.ctime(), flush=True)
        pd.DataFrame(receipts).to_csv(RESULTS/f"runs_{stage}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=STAGES, nargs="+")
    run(parser.parse_args().stage)
