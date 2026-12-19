"""Screen all 924 development clips more densely than the initial eight-frame guard."""
import io
import json
from zipfile import ZipFile
import av
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from source_audit import LOCAL, RESULTS, DATA, development


def candidates(small, d):
    n, steps, side = small.shape[:3]
    rgb = small.reshape(n*steps, side, side, 3).astype("f4")
    gray = rgb @ np.array([.299, .587, .114], dtype="f4")
    gray -= gray.mean((1, 2), keepdims=True)
    norm = gray.std((1, 2), keepdims=True)
    gray = gray / np.maximum(norm*side, 1.) * (norm > 15)
    group = d.group.to_numpy()
    results = []
    for flip in (False, True):
        x = gray.reshape(n*steps, -1)
        z = np.ascontiguousarray(gray[:, :, ::-1].reshape(n*steps, -1)) if flip else x
        for start in range(0, len(x), 256):
            similarity = x[start:start+256] @ z.T
            p, q = np.where(similarity > .94)
            p += start
            ok = (p//steps < q//steps) & (group[p//steps] != group[q//steps])
            p, q = p[ok], q[ok]
            for begin in range(0, len(p), 512):
                u, v = p[begin:begin+512], q[begin:begin+512]
                other = rgb[v, :, ::-1] if flip else rgb[v]
                dist = np.abs(rgb[u]-other).mean((1, 2, 3))
                for a,b,m in zip(u, v, dist):
                    if m < 12:
                        results.append((a//steps, b//steps, flip, a%steps, b%steps,
                                        similarity[a-start, b], m))
    return pd.DataFrame(results, columns=["i","j","flip","t1","t2","corr","mad"])


def metadata(d):
    records = []
    with ZipFile(DATA/"rlvs.zip") as z:
        for row in d.itertuples():
            with av.open(io.BytesIO(z.read(row.entry))) as v:
                st = v.streams.video[0]
                seconds = float(st.duration*st.time_base) if st.duration else v.duration/1e6
                records.append(dict(clip=row.clip, seconds=seconds, frames=row.decoded_frames,
                                    width=row.width, height=row.height))
    df = pd.DataFrame(records)
    df.to_csv(RESULTS/"durations.csv", index=False)
    return df.seconds


def main():
    d = development()
    secs = metadata(d)
    small = np.load(LOCAL/"small.npy", mmap_mode="r")
    assert len(small) == len(d)
    pairs = candidates(small, d)
    pairs["strict"] = (pairs["corr"] > .964) & (pairs.mad < 8)
    pairs.to_csv(LOCAL/"frame_matches.csv", index=False)
    table = pd.read_csv(RESULTS/"partitions.csv")
    rows = []
    for (i,j,flip), group in pairs.groupby(["i","j","flip"]):
        rows.append(dict(i=i, j=j, a=d.at[i,"clip"], b=d.at[j,"clip"], flip=flip,
                         group_a=d.at[i,"group"], group_b=d.at[j,"group"],
                         label_a=d.at[i,"label"], label_b=d.at[j,"label"],
                         max_corr=group["corr"].max(), min_mad=group.mad.min(),
                         strict_pairs=group.strict.sum(), loose_pairs=len(group),
                         distinct_a=group.t1.nunique(), distinct_b=group.t2.nunique(),
                         crosses="".join(s for s in "ABCDE" if table.at[i,s] != table.at[j,s])))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS/"overlap_candidates.csv", index=False)
    counts = dict(frames_per_clip=24, clips=len(d), pairs=len(rows),
                  strict_pairs=sum(int(r["strict_pairs"]>0) for r in rows),
                  multi_frame=sum(int(min(r["distinct_a"], r["distinct_b"])>=2) for r in rows),
                  median_seconds=float(secs.median()), min_seconds=float(secs.min()),
                  max_seconds=float(secs.max()), over_ten_seconds=int((secs>10).sum()))
    (RESULTS/"overlap_summary.json").write_text(json.dumps(counts,indent=2)+"\n", encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
