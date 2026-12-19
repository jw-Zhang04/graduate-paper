"""Sample raw frames at teacher times for a fixed-compute augmentation test."""
import io
import threading
from concurrent.futures import ThreadPoolExecutor
from zipfile import ZipFile

import av
import numpy as np
import pandas as pd

from source_audit import DATA, LOCAL, development
from regroup import OUT


def native_check(d):
    # Recheck the seven high-similarity runs at a larger spatial size.
    pairs = pd.read_csv(OUT/"sampled_overlap.csv")
    by_clip = d.set_index("clip")
    out = []
    with ZipFile(DATA/"rlvs.zip") as z:
        def segment(clip, start, n):
            row = by_clip.loc[clip]
            with av.open(io.BytesIO(z.read(row.entry))) as v:
                st = v.streams.video[0]
                st.codec_context.thread_count = 1
                frames = []
                for i,frame in enumerate(v.decode(st)):
                    if i >= start+n:
                        break
                    if i>=start:
                        frames.append(frame.reformat(width=224,height=224,format="rgb24").to_ndarray())
            assert len(frames)==n
            return np.stack(frames).astype("f4")
        for r in pairs.itertuples():
            a,b = segment(r.a,r.start_a,r.length),segment(r.b,r.start_b,r.length)
            if r.flip:
                b=b[:,:,::-1]
            dx,dy=np.diff(a,axis=0),np.diff(b,axis=0)
            num = np.sum(dx*dy,dtype="f8")
            den = np.sqrt(np.sum(dx*dx,dtype="f8")*np.sum(dy*dy,dtype="f8"))
            out.append(dict(a=r.a,b=r.b,length=r.length,mad_224=float(np.abs(a-b).mean()),
                            motion_cosine_224=num/den,frac_changed_gt10=float((np.abs(dx)>10).mean())))
    pd.DataFrame(out).to_csv(OUT/"overlap_224.csv",index=False)


def build(d):
    rgb = np.load(DATA/"rlvs_full_rgb.npy", mmap_mode="r")
    total = np.empty((len(d),16,64,64,3),dtype=np.uint8)
    thread = threading.local()
    archives = []
    def sample(r):
        if not hasattr(thread,"archive"):
            thread.archive=ZipFile(DATA/"rlvs.zip")
            archives.append(thread.archive)
        centers=np.array(list(map(int,r.frame_indices.split())))
        other=(np.arange(16)*2+1)*int(r.decoded_frames)//32
        assert np.all(other[::2]<centers) and np.all(centers<other[1::2])
        need=set(centers)|set(other)
        with av.open(io.BytesIO(thread.archive.read(r.entry))) as v:
            st=v.streams.video[0]
            st.codec_context.thread_count=1
            x={i:f.reformat(width=64,height=64,format="rgb24").to_ndarray()
               for i,f in enumerate(v.decode(st)) if i in need}
        np.testing.assert_array_equal(np.stack([x[i] for i in centers]),rgb[r.index])
        return np.stack([x[i] for i in other])
    try:
        with ThreadPoolExecutor(2) as pool:
            for i,frames in enumerate(pool.map(sample,d.itertuples(index=False))):
                total[i]=frames
                if i%200==0:
                    print("time offsets",i+1,flush=True)
    finally:
        for z in archives:
            z.close()
    np.save(LOCAL/"offset_frames.npy",total)
    np.save(LOCAL/"offset_ids.npy",d["index"].to_numpy())
    print("verified center frames",len(d)*8,"additional frames",len(d)*16,flush=True)


if __name__=="__main__":
    d=development()
    native_check(d)
    build(d)
