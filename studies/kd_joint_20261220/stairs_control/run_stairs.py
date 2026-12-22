"""Only the non-stair targets seen directly by the body differ after step 300."""
import sys
from copy import deepcopy
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

from student import OUT, ORIG, ce, FOLDS, batch, advance, data_args, torch, logits, np, pd
from target_groups import DATA

ARMS = ("G", "O", "F", "A", "R")
USE = ("tree", "deep")
WEIGHTS = (50, 25)
PATHS = OUT / "runs"


def folder(teacher, weight):
    return PATHS / f"{teacher}{weight}"


def same(net, path, key):
    expected = torch.load(path, map_location="cpu", weights_only=True)[key]
    assert all(torch.equal(t, expected[name]) for name, t in net.state_dict().items()), (path, key)


def fit(job):
    teacher, weight, h, s = job
    tag = f"fold{h}_{s}"
    stem = folder(teacher, weight) / tag
    if stem.with_suffix(".npz").is_file():
        assert stem.with_suffix(".pt").is_file()
        return tag
    alpha = weight / 100
    with np.load(DATA / f"{teacher}{h}.npz") as f:
        q = {a: torch.from_numpy(f[a]) for a in f}
    raw, _, _, fold, meta, test = ce.train.tensors
    ty, tu, tf = meta["eval"]
    stage, stream = batch((h,), s)
    assert len(q["G"]) == len(stream[0])
    advance(stage, stream, 300, (q["P"], q["G"]), alpha)
    replay = teacher == "tree" and weight == 50
    if replay:
        old = torch.load(ORIG / "paths" / (tag + ".pt"), map_location="cpu", weights_only=True)["Plus_G"][
            300
        ]
        assert all(torch.equal(v, old[k]) for k, v in stage[0].state_dict().items())
    x, held = raw[fold != h], test[tf == h]
    models = {"start": stage[0].state_dict()}
    results = {"held_index": np.flatnonzero(tf == h), "fit_index": np.flatnonzero(fold != h)}
    for arm in ARMS + (("M",) if "M" in q else ()):
        branch = deepcopy(stage)
        grad = advance(branch, stream, 600, (q[arm], q["G"]), alpha, record=True)
        net = branch[0]
        if arm == "G":
            first = grad
            if replay:
                same(net, ORIG / "switch" / (tag + ".pt"), ("P_to_G", 600))
        elif replay and arm == "O":
            same(net, ORIG / "sources" / (tag + ".pt"), "O")
        head = sum(p.numel() for p in net.head.parameters())
        assert torch.equal(grad[-head:], first[-head:])
        models[arm] = net.state_dict()
        results[arm + "_grad"] = (grad - first).numpy()
        results[arm] = logits(net, held)
        results[arm + "_train"] = logits(net, x)
    torch.save(models, stem.with_suffix(".pt"))
    np.savez_compressed(stem.with_suffix(".npz"), **results)
    return tag


def main():
    start = perf_counter()
    jobs = []
    for weight in WEIGHTS:
        for teacher in USE:
            folder(teacher, weight).mkdir(exist_ok=True, parents=True)
            jobs.extend((teacher, weight, h, s) for s in ce.SEEDS for h in FOLDS)
    args = data_args({})
    print("ready", len(jobs), "paired starts", flush=True)
    with ProcessPoolExecutor(6, initializer=ce.init_workers, initargs=args) as pool:
        for i, tag in enumerate(pool.map(fit, jobs)):
            if i == 0 or (i + 1) % 4 == 0:
                print(
                    i + 1, "/", len(jobs), *jobs[i][:2], tag, int(perf_counter() - start), "s", flush=True
                )


if __name__ == "__main__":
    main()
