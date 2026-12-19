"""Run a separate ledger for the stronger grouping and the same-validation controls."""
import argparse
import time
import numpy as np
import pandas as pd
import torch

from source_audit import DATA, LOCAL
from regroup import OUT, SCHEMES, read_corrected
from partitions import SEEDS, split_indices
from students import configure, MAIN, batch_sizes, fold_data, fit

STAGES = ("purge", "primary", "random", "strict", "inner", "tail", "drop", "mechanism", "hybrid",
          "fixed_time", "jitter")


def tasks(stage, table):
    schemes = "KL" if stage == "purge" else "F" if stage in ("strict","random") else SCHEMES
    seeds = SEEDS if stage == "primary" else SEEDS[:3] if stage == "random" else SEEDS[:6]
    names = {"random":("ce",), "mechanism":("hard","shuffle","tier","mean","loo"),
             "hybrid":("low","high")}.get(stage,MAIN)
    for s in schemes:
        for f in range(4):
            if stage == "purge":
                if not table[s+str(f)].eq(-1).any():
                    continue
            else:
                n = int((table[s] != f).sum())
                if stage == "tail" and batch_sizes(n,True) == batch_sizes(n,False):
                    continue
            for seed in seeds:
                for name in names:
                    yield stage, s, f, seed, name, seed


def run(stages):
    configure()
    d, table = read_corrected()
    hints = pd.read_csv(OUT/"hints.csv.gz",float_precision="round_trip")
    pixels = np.load(DATA/"rlvs_full_rgb.npy", mmap_mode="r")
    initial_tf32 = torch.backends.cudnn.allow_tf32
    initial_mm = torch.backends.cuda.matmul.allow_tf32
    for stage in stages:
        torch.backends.cudnn.allow_tf32 = False if stage=="strict" else initial_tf32
        torch.backends.cuda.matmul.allow_tf32 = False if stage=="strict" else initial_mm
        if stage in ("fixed_time","jitter"):
            np.testing.assert_array_equal(np.load(LOCAL/"offset_ids.npy"),d["index"])
            offsets = np.load(LOCAL/"offset_frames.npy",mmap_mode="r")
        jobs = list(tasks(stage,table))
        print("corrected", stage,len(jobs),time.ctime(),flush=True)
        rows, last = [], None
        for k, job in enumerate(jobs,1):
            s,f = job[1:3]
            if last != (s,f):
                data = fold_data(d,table,hints,pixels,s,f,stage=="inner")
                last = s,f
                if stage in ("fixed_time","jitter"):
                    data["offsets"] = torch.from_numpy(offsets[data["tr"]]).cuda()
                if stage == "random":
                    perm = np.random.default_rng(5121208+f).permutation(len(data["tr"]))
                    old = data["y"]
                    data["y"] = old[torch.from_numpy(perm).cuda()]
                    assert torch.equal(torch.bincount(data["y"]), torch.bincount(old))
            record = fit(*job,data)
            rows.append({**record["config"], "checked":record["checked"], "seconds":record["seconds"]})
            if k==1 or k%12==0 or k==len(jobs):
                print(stage, k, "/", len(jobs), *job[1:5],record["seconds"],time.ctime(),flush=True)
        pd.DataFrame(rows).to_csv(OUT/f"runs_{stage}.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=STAGES)
    run(parser.parse_args().stages)
