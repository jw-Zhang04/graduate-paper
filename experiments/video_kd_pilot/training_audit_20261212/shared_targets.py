"""Transmit shared teacher probabilities, with zero or one tier bit per training clip."""
import argparse
from io import BytesIO

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from collect import score_stage
from partitions import SEEDS, split_indices
from regroup import OUT, SCHEMES, read_corrected
from source_audit import DATA

STAGES = ("shared0","shared1")


def encode(y, q, stage):
    """One packet per training fold. q contains T=2 positive probabilities, raw then flipped."""
    if stage == "shared0":
        tags, bits = y, b""
    else:
        assert stage == "shared1"
        confidence = np.where(y == 1, q.mean(1), 1 - q.mean(1))
        high = np.zeros(len(y), dtype=np.uint8)
        for label in (0, 1):
            ix = np.flatnonzero(y == label)
            order = ix[np.argsort(confidence[ix], kind="stable")]
            high[order[len(order)//2:]] = 1
        tags, bits = 2*y + high, np.packbits(high, bitorder="little").tobytes()
    table = np.array([q[tags == k].mean(0) for k in np.unique(tags)], dtype="<f4")
    return table.tobytes() + bits


def decode(y, stream, stage):
    count = 2 if stage == "shared0" else 4
    table = np.frombuffer(stream.read(8*count), dtype="<f4").reshape(count,2)
    assert np.all((table > 0) & (table < 1))
    if stage == "shared0":
        return table[y]
    assert stage == "shared1"
    packed = np.frombuffer(stream.read((len(y)+7)//8), dtype=np.uint8)
    high = np.unpackbits(packed, bitorder="little")
    assert len(high) >= len(y) and not high[len(y):].any()
    return table[2*y + high[:len(y)]]


def folds(d, table):
    for s in SCHEMES:
        for f in range(4):
            tr, va = split_indices(d, table, s, f)
            yield s, f, tr, va, d.label.to_numpy()[tr]


def prepare(write=False):
    d, table = read_corrected()
    hints = pd.read_csv(OUT/"hints.csv.gz", float_precision="round_trip")
    tiers = pd.read_csv(OUT/"pro_targets.csv.gz")
    blobs = {stage:bytearray() for stage in STAGES}
    for s,f,tr,_,y in folds(d,table):
        h = hints[(hints.scheme == s) & (hints.fold == f) & ~hints.inner]
        plan = tiers[(tiers.scheme == s) & (tiers.fold == f)]
        np.testing.assert_array_equal(h.row, tr)
        np.testing.assert_array_equal(plan.row, tr)
        q = expit(h[["raw","flip"]].to_numpy()/2)
        for stage,tags in zip(STAGES, (y, 2*y + plan.tier.to_numpy())):
            packet = encode(y,q,stage)
            stream = BytesIO(packet)
            actual = decode(y,stream,stage)
            assert not stream.read()
            # Recompute using the archived training tiers rather than the encoder's ranks.
            expected = pd.DataFrame(q).groupby(tags).transform("mean").to_numpy()
            np.testing.assert_array_equal(actual, expected.astype("f4"))
            assert len(np.unique(actual,axis=0)) == (2 if stage == "shared0" else 4)
            blobs[stage].extend(packet)
    for stage,blob in blobs.items():
        dest = OUT/f"{stage}.bin"
        if write:
            dest.write_bytes(blob)
        assert dest.read_bytes() == blob
        print(stage, len(blob), "bytes for 20 folds")


def train(stage):
    import torch
    from students import configure, fit, student_inputs

    configure()
    d, table = read_corrected()
    pixels = np.load(DATA/"rlvs_full_rgb.npy", mmap_mode="r")
    runs = []
    with (OUT/f"{stage}.bin").open("rb") as stream:
        for s,f,tr,va,y in folds(d,table):
            q = decode(y, stream, stage)
            z = torch.tensor(logit(q.astype("f8")), device="cuda", dtype=torch.float32)
            target = torch.stack([-z,z], dim=-1)
            np.testing.assert_allclose(torch.softmax(target/2,-1)[...,1].cpu(), q, atol=2e-7, rtol=0)
            data = student_inputs(d,pixels,tr,va,{stage:target})
            for seed in SEEDS:
                record = fit(stage,s,f,seed,stage,seed,data)
                runs.append({**record["config"],"seconds":record["seconds"]})
            print(stage, s, f, len(runs), "of 240", flush=True)
        assert not stream.read() and len(runs) == 240
    pd.DataFrame(runs).to_csv(OUT/f"runs_{stage}.csv", index=False)
    score_stage(stage,True)


def check_batches():
    """Replay the first batch after epoch 15 separately from student training."""
    import torch
    from batch_checks import check, draw
    from students import Model, configure

    configure()
    d, table = read_corrected()
    hints = pd.read_csv(OUT/"hints.csv.gz", float_precision="round_trip")
    pixels = np.load(DATA/"rlvs_full_rgb.npy", mmap_mode="r")
    model = Model(8).to(device="cuda", memory_format=torch.channels_last_3d)
    for stage in STAGES:
        runs = pd.read_csv(OUT/f"runs_{stage}.csv")
        checks = []
        with (OUT/f"{stage}.bin").open("rb") as stream:
            for s,f,tr,va,y in folds(d,table):
                h = hints[(hints.scheme == s) & (hints.fold == f) & ~hints.inner]
                np.testing.assert_array_equal(h.row, tr)
                probs = {stage:decode(y,stream,stage), "kd":expit(h[["raw","flip"]].to_numpy()/2)}
                for rec in runs[(runs.scheme == s) & (runs.fold == f)].itertuples():
                    idx, flips = draw(rec.seed,len(tr))
                    frames = pixels[d["index"].to_numpy()[tr[idx]]]
                    frames[flips] = frames[flips,:,:,::-1,:]
                    batch = torch.from_numpy(frames).cuda()
                    checks.append(check(model,rec,batch,y[idx],probs,idx,flips,tr,va))
                print(stage,s,f,len(checks),"of 240 checked",flush=True)
            assert not stream.read() and len(checks) == 240
        pd.DataFrame(checks).to_csv(OUT/f"checks_{stage}.csv",index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("prepare","check",*STAGES))
    task = parser.parse_args().task
    if task == "prepare":
        prepare(write=True)
    elif task == "check":
        check_batches()
    else:
        train(task)
