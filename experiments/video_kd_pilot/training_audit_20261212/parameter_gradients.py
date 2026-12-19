"""Compare losses and native parameter gradients on exactly the same training batch."""
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from source_audit import DATA, LOCAL, RESULTS, development
from partitions import OLD, SEEDS, GRID
from students import Model, seed_all, configure, loss_terms, path_for, fold_data


def cosine(a, b):
    return float(F.cosine_similarity(a,b,dim=0))


def check_batch(model, x, y, hint):
    model.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        z = model(x).float()
    # The teacher is deliberately given a gradient flag to check detachment.
    hint = hint.detach().requires_grad_(True)
    q = torch.softmax(hint.detach().double()/2,1)
    p = z.detach().double().softmax(1)
    pt = (z.detach().double()/2).softmax(1)
    truth = F.one_hot(y,2).double()
    ce = loss_terms(z, y, "ce")[0]
    kd = loss_terms(z, y, "kd_ce", hint)[0]
    hard = loss_terms(z, y, "kd_ce", 200*truth.float())[0]
    assert torch.autograd.grad(kd, hint, allow_unused=True, retain_graph=True)[0] is None
    gradients = []
    errors = []
    expected = ((p-truth), .5*(p-truth)+(pt-q), .5*(p-truth)+(pt-truth))
    for objective, formula in zip((ce,kd,hard),expected):
        g,*params = torch.autograd.grad(objective, (z,*model.parameters()), retain_graph=True)
        errors.append(float((g.double()-formula/len(y)).abs().max()))
        vec = torch.cat([t.flatten() for t in params]).double()
        assert len(vec)==19258
        gradients.append(vec)
    assert max(errors)<1e-7
    a,b,c = gradients
    return (z[:,1]-z[:,0]).detach().cpu().numpy(), dict(
        max_derivative_error=max(errors), ce_kd_cosine=cosine(a,b), kd_hard_cosine=cosine(b,c),
        ce_hard_cosine=cosine(a,c), norm_kd_over_ce=float(b.norm()/a.norm()),
        soft_minus_hard_over_kd=float((b-c).norm()/b.norm()), norm_ce=float(a.norm()), norm_kd=float(b.norm()))


def study(corrected):
    configure()
    if corrected:
        from regroup import OUT as base, SCHEMES, read_corrected
        d, table = read_corrected()
        schemes, stage, seeds = SCHEMES, "primary", SEEDS
    else:
        base = RESULTS
        d = development()
        table = pd.read_csv(base/"partitions.csv")
        schemes, stage, seeds = "A", "replay", OLD
    hints = pd.read_csv(base/"hints.csv.gz", float_precision="round_trip")
    images = np.load(DATA/"rlvs_full_rgb.npy", mmap_mode="r")
    rows = []
    for s in schemes:
        for f in range(4):
            data = fold_data(d, table, hints, images, s, f)
            for seed in seeds:
                folder = path_for(stage, s, f, seed, "kd", seed)
                states = torch.load(folder/"states.pt", map_location="cpu", weights_only=True)
                with np.load(folder/"outputs.npz") as z:
                    trace = z["trace"]
                rng = np.random.default_rng(seed+10000)
                seed_all(seed)
                model = Model(8).to(device="cuda", memory_format=torch.channels_last_3d)
                for e in range(max(GRID)+1):
                    idx = torch.from_numpy(rng.permutation(len(data["tr"]))[:32]).cuda()
                    view = torch.from_numpy(rng.random(len(data["tr"]))<.5).cuda()[idx]
                    if e and e not in GRID:
                        continue
                    if e:
                        model.load_state_dict(states[e])
                    batch = data["x"][idx]
                    x = torch.where(view[:,None,None,None,None],batch.flip([3]),batch)
                    y = data["y"][idx]
                    q = data["hints"]["kd"][idx,view.long()]
                    m, info = check_batch(model,x,y,q)
                    if e < max(GRID):
                        np.testing.assert_array_equal(m, trace[e,:len(y)])
                    rows.append(dict(scheme=s,fold=f,seed=seed,after_epoch=e,
                                     replayed_next_logits=e<max(GRID), **info))
    df = pd.DataFrame(rows)
    df.to_csv(base/f"parameter_gradients_{stage}.csv", index=False)
    print(df.groupby("after_epoch")[["ce_kd_cosine","kd_hard_cosine","norm_kd_over_ce",
                                   "soft_minus_hard_over_kd"]].mean().round(4))
    print("batches", len(df), "max error",df.max_derivative_error.max())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--corrected", action="store_true")
    study(parser.parse_args().corrected)
