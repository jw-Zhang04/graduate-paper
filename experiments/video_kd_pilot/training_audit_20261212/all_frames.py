"""Every decoded frame, across different original groups, both orientations."""
import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import av
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from source_audit import DATA, LOCAL, RESULTS, development


def decode(d):
    cache = LOCAL/"all16.npy"
    shape = (int(d.decoded_frames.sum()), 16, 16, 3)
    if cache.exists():
        rgb = np.load(cache, mmap_mode="r")
        assert rgb.shape == shape
        return rgb
    thread = threading.local()
    archives = []
    def frames(row):
        if not hasattr(thread, "archive"):
            thread.archive = ZipFile(DATA/"rlvs.zip")
            archives.append(thread.archive)
        with av.open(io.BytesIO(thread.archive.read(row.entry))) as v:
            st = v.streams.video[0]
            st.codec_context.thread_count = 1
            x = np.stack([f.reformat(width=16, height=16, format="rgb24").to_ndarray()
                          for f in v.decode(st)])
        assert len(x) == row.decoded_frames
        return x
    rgb = np.empty(shape, dtype=np.uint8)
    try:
        with ThreadPoolExecutor(3) as pool:
            pos = 0
            for k, x in enumerate(pool.map(frames, d.itertuples())):
                rgb[pos:pos+len(x)] = x
                pos += len(x)
                if k%200 == 0:
                    print("decode", k+1, pos, time.ctime(), flush=True)
        assert pos == len(rgb)
    finally:
        for z in archives:
            z.close()
    np.save(cache, rgb)
    return rgb


def scan(d, rgb):
    gray = rgb @ np.array([.299,.587,.114], dtype="f4")
    gray -= gray.mean((1, 2), keepdims=True)
    std = gray.std((1, 2), keepdims=True)
    gray /= np.maximum(std*16, 1.)
    gray *= std > 15
    ids = np.repeat(np.arange(len(d)), d.decoded_frames.to_numpy())
    group = d.group.to_numpy()[ids]
    n = len(ids)
    offset = np.r_[0, np.cumsum(d.decoded_frames.to_numpy())[:-1]]
    x = gray.reshape(n,-1)
    rows = []
    for flip in (False, True):
        z = np.ascontiguousarray(gray[:, :, ::-1].reshape(n,-1)) if flip else x
        matches = {}
        for st in range(0, n, 2048):
            for right in range(st, n, 4096):
                cc = x[st:st+2048] @ z[right:right+4096].T
                u,v = np.where(cc > .964)
                u += st
                v += right
                keep = (u < v) & (group[u] != group[v])
                u,v = u[keep],v[keep]
                for k in range(0, len(u), 1024):
                    a,b = u[k:k+1024],v[k:k+1024]
                    other = rgb[b, :, ::-1] if flip else rgb[b]
                    dist = np.abs(rgb[a].astype("i2") - other).mean((1,2,3))
                    ok = dist < 8
                    for i,j,m in zip(a[ok], b[ok], dist[ok]):
                        pair = (ids[i],ids[j])
                        r = cc[i-st,j-right]
                        if pair not in matches:
                            matches[pair] = dict(i=pair[0], j=pair[1], flip=flip, n=0, min_mad=8., max_corr=0.)
                        row = matches[pair]
                        if m < row["min_mad"]:
                            row.update(min_mad=m, t1=i-offset[ids[i]], t2=j-offset[ids[j]])
                        row["max_corr"] = max(row["max_corr"], r)
                        row["n"] += 1
            if st%16384 == 0:
                print("screen", flip, st, n, len(matches), time.ctime(), flush=True)
        rows.extend(matches.values())
    return pd.DataFrame(rows)


if __name__ == "__main__":
    d = development()
    with threadpool_limits(limits=2):
        rgb = decode(d)
        pairs = scan(d, rgb)
    pairs.to_csv(RESULTS/"all_frame_candidates.csv", index=False)
    result = dict(n_clips=len(d), frames=len(rgb), orientations=2, candidates=len(pairs),
                  group_edges=len({tuple(sorted((d.group.iloc[i],d.group.iloc[j]))) for i,j in zip(pairs.i,pairs.j)}))
    print(result)
    (RESULTS/"all_frame_summary.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
