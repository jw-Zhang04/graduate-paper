"""Quantify long runs of matching frames and motion, separately from source heuristics."""
import argparse
import io
from functools import lru_cache
from zipfile import ZipFile
import av
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from source_audit import DATA, LOCAL, RESULTS, development


def track(mask):
    # Find the longest run along one same-speed time offset in a clip pair.
    i,j = np.nonzero(mask)
    if not len(i):
        return 0, 0, 0
    sort = np.lexsort((i, i-j))
    i,j = i[sort],j[sort]
    breaks = np.flatnonzero((np.diff(i) != 1) | (np.diff(j) != 1)) + 1
    boundaries = np.r_[0, breaks, len(i)]
    lengths = np.diff(boundaries)
    start = boundaries[lengths.argmax()]
    return int(i[start]), int(j[start]), int(lengths.max())


def compare(a, b, flip):
    if flip:
        b = b[:, :, ::-1]
    def norm(x):
        y = x.astype("f4") @ np.array([.299,.587,.114], dtype="f4")
        y = y.reshape(len(y), -1)
        y -= y.mean(axis=1, keepdims=True)
        valid = y.std(1) > 15
        return y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1.) * valid[:,None]
    cor = norm(a) @ norm(b).T
    ii,jj = np.where(cor > .96)
    mad = np.full(cor.shape, np.inf)
    for k in range(0, len(ii), 256):
        i,j = ii[k:k+256], jj[k:k+256]
        mad[i,j] = np.abs(a[i].astype("i2") - b[j]).mean((1,2,3))
    out = dict(max_corr=cor.max(), min_mad=mad.min() if np.isfinite(mad).any() else np.nan)
    for mode, r, u in (("tight", .995, 3.), ("near", .98, 6.), ("screen", .964, 8.)):
        i,j,n = track((cor > r) & (mad < u))
        info = dict(start_a=i, start_b=j, length=n)
        if n:
            left, right = a[i:i+n].astype("f4"), b[j:j+n].astype("f4")
            info["mae"] = np.abs(left-right).mean()
            info["drift"] = np.abs(left[0]-left[-1]).mean()
            if n > 1:
                dx = np.diff(left, axis=0).ravel()
                dy = np.diff(right, axis=0).ravel()
                info["motion_corr"] = (dx@dy) / max(np.linalg.norm(dx)*np.linalg.norm(dy), 1.)
        out.update({mode+"_"+k:v for k,v in info.items()})
    return out


def verify(pairs):
    d = development()
    table = pd.read_csv(RESULTS/"partitions.csv")
    with ZipFile(DATA/"rlvs.zip") as z:
        @lru_cache(maxsize=10)
        def load(i):
            with av.open(io.BytesIO(z.read(d.entry.iloc[i]))) as v:
                st = v.streams.video[0]
                st.codec_context.thread_count = 1
                frames = np.stack([f.reformat(width=64, height=64, format="rgb24").to_ndarray()
                                   for f in v.decode(st)])
            assert len(frames) == d.decoded_frames.iloc[i]
            return frames
        records = []
        for (i,j,flip) in pairs[["i", "j", "flip"]].drop_duplicates().itertuples(index=False, name=None):
            row = dict(i=i, j=j, a=d.at[i,"clip"], b=d.at[j,"clip"], flip=flip,
                       group_a=d.at[i,"group"], group_b=d.at[j,"group"],
                       label_a=d.at[i,"label"], label_b=d.at[j,"label"],
                       crosses="".join(s for s in "ABCDE" if table.at[i,s] != table.at[j,s]))
            records.append({**row, **compare(load(i), load(j), flip)})
        return pd.DataFrame(records).sort_values(["tight_length", "near_length", "screen_length"], ascending=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", action="store_true")
    suffix = "dense" if parser.parse_args().dense else "initial"
    candidates = pd.read_csv(RESULTS/"overlap_candidates.csv")
    if suffix == "dense":
        candidates = pd.concat([candidates, pd.read_csv(RESULTS/"all_frame_candidates.csv")], ignore_index=True)
    with threadpool_limits(limits=1):
        out = verify(candidates)
    out.to_csv(RESULTS/f"sequences_{suffix}.csv", index=False)
    print(out[["a","b","tight_length","near_length","screen_length","near_motion_corr","crosses"]].head(15).to_string(index=False))
