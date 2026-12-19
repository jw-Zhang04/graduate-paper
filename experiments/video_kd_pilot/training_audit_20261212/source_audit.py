"""Re-decode the development clips, check student inputs and frozen teacher representations."""
import argparse
import io
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import av
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
P = ROOT.parent
DATA = P.parents[1] / "data/video_har"
LOCAL = ROOT / "local"
RESULTS = ROOT / "results"


def development():
    m = pd.read_csv(P / "grouped_v2/manifest.csv").query("dataset=='rlvs_full'")
    assert m["clip"].is_unique and m["index"].is_unique
    d = m.loc[m.fold >= 0].reset_index(drop=True)
    assert len(d) == 924 and d.group.nunique() == 80
    assert d.groupby("group")[["fold", "label"]].nunique().eq(1).all().all()
    assert set(d.group).isdisjoint(m.loc[m.fold == -1, "group"])
    excluded = m[m.group.isin(d.group) & (m.fold == -2)]
    assert excluded.split.eq("near_copy").all()
    edges = pd.read_csv(P / "grouped_v2/group_edges.csv")
    lookup = m.set_index("clip").group
    a, b = edges.clip_a.map(lookup), edges.clip_b.map(lookup)
    mask = edges.clip_a.isin(d["clip"]) | edges.clip_b.isin(d["clip"])
    assert a[mask].eq(b[mask]).all()
    return d


def cached_features(d):
    with np.load(P / "pretrained_teacher/features.npz") as z:
        ids = pd.Index(z["clips"])
        ix = ids.get_indexer(d["clip"])
        assert ids.is_unique and np.all(ix >= 0)
        x = z["x"][ix]
    assert x.shape == (len(d), 2, 512) and np.isfinite(x).all()
    return x


def student(d):
    cache = np.load(DATA / "rlvs_full_rgb.npy", mmap_mode="r")
    assert cache.shape == (2000, 8, 64, 64, 3) and cache.dtype == np.uint8
    thread = threading.local()
    archives = []

    def check(r):
        name = PurePosixPath(r.entry)
        m = re.fullmatch(r"(NV|V)_(\d+)\.(mp4|avi)", name.name, re.I)
        assert m and int(m[2]) == r.number and r.clip == "rlvs/" + name.name
        assert name.parent.name.lower() == ("violence" if r.label else "nonviolence")
        assert (m[1].upper() == "V") == r.label and r.index == r.number - 1 + 1000*r.label
        if not hasattr(thread, "archive"):
            thread.archive = ZipFile(DATA / "rlvs.zip")
            archives.append(thread.archive)
        blob = thread.archive.read(r.entry)
        assert len(blob) == r.bytes
        # Determine the actual length from the decoder, independent of stream metadata.
        n = r.decoded_frames
        def indices(k):
            return [int((j + .5) * n / k) for j in range(k)]
        wanted = set(indices(8) + indices(24))
        with av.open(io.BytesIO(blob)) as f:
            stream = f.streams.video[0]
            stream.codec_context.thread_count = 1
            frames = {}
            count = 0
            for i, frame in enumerate(f.decode(stream)):
                count += 1
                if i in wanted:
                    frames[i] = frame
        assert n == count and n >= 8
        assert indices(8) == list(map(int, r.frame_indices.split()))
        def rgb(i, side):
            return frames[i].reformat(width=side, height=side, format="rgb24").to_ndarray()
        for j, i in enumerate(indices(8)):
            if not np.array_equal(rgb(i, 64), cache[r.index, j]):
                raise ValueError(f"cache mismatch in {r.clip} frame {i}")
        return np.stack([rgb(i, 24) for i in indices(24)])

    try:
        with ThreadPoolExecutor(4) as pool:
            small = []
            for i, value in enumerate(pool.map(check, d.itertuples(index=False))):
                small.append(value)
                if i % 150 == 0:
                    print("decoded", i+1, flush=True)
    finally:
        for arch in archives:
            arch.close()
    np.save(LOCAL / "small.npy", np.stack(small))
    return dict(clips=len(d), student_frames_checked=8*len(d), groups=d.group.nunique(),
                min_frames=int(d.decoded_frames.min()), max_frames=int(d.decoded_frames.max()),
                cross_fold_group_edges=0, cache_pixel_mismatches=0, archive_id_label_mismatches=0)


def encoder(d):
    sys.path.insert(0, str(P / "pretrained_teacher"))
    import torch
    import teacher
    torch.set_num_threads(2)
    old = cached_features(d)
    new = teacher.features(d)
    diff = np.abs(new - old)
    np.save(LOCAL / "new_features.npy", new)
    # The archive was encoded in batches of eight, with a final partial batch.
    # Only recreate that batch if every one of its rows belongs to development.
    with np.load(P / "pretrained_teacher/features.npz") as z:
        suffix = z["clips"][-(len(z["clips"]) % 8):]
    ix = pd.Index(d["clip"]).get_indexer(suffix)
    same_shape = new.copy()
    assert (ix >= 0).all() and 0 < len(ix) < 8
    same_shape[ix] = teacher.features(d.iloc[ix])
    assert np.array_equal(same_shape, old)
    return dict(clips=len(d), views=2, exactly_equal_rows=int(np.all(diff == 0, axis=(1, 2)).sum()),
                different_clips=d.loc[np.any(diff != 0, axis=(1, 2)), "clip"].tolist(),
                exact_after_restoring_tail_shape=len(d), original_tail_size=len(ix),
                max_abs_difference=float(diff.max()), mean_abs_difference=float(diff.mean()),
                min_view_cosine=float(((new * old).sum(-1) / (
                    np.linalg.norm(new, axis=2) * np.linalg.norm(old, axis=2))).min()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["student", "encoder"])
    stage = parser.parse_args().stage
    LOCAL.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    result = (student if stage == "student" else encoder)(development())
    print(result)
    (RESULTS / f"{stage}_check.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
