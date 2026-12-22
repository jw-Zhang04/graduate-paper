"""Replay one archived all-activity seed, retaining train predictions only in memory."""
from pathlib import Path
from tempfile import TemporaryDirectory
from concurrent.futures import ProcessPoolExecutor
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"action_review"))
import all_actions as aa
import numpy as np
import pandas as pd

DEST = HERE/"results"


def replay(job):
    train = []
    h,_,steps,test = aa.fit(job, train_scores=train)
    return h,steps,train,test


def run(ds):
    seed = aa.ce.SEEDS[0]
    assert seed == 9101
    old = pd.read_csv(aa.DEST/f"{ds}_predictions.csv.gz")
    with TemporaryDirectory(dir=DEST) as tmp:
        orig = aa.DEST
        try:
            aa.DEST = Path(tmp)
            d,x = aa.clean(ds)
        finally:
            aa.DEST = orig
    pd.testing.assert_frame_equal(old[d.columns],d)
    inputs = aa.ce.worker_args(d.assign(**{"eval":False}),x,{})
    rows = []
    with ProcessPoolExecutor(4,initializer=aa.ce.init_workers,initargs=inputs) as pool:
        for h,steps,train,test in pool.map(replay,[(ds,h,seed) for h in range(4)]):
            held = d.fold==h
            assert old[held].steps.eq(steps).all()
            for stage,a,b in zip(("mid","ce"),train,test,strict=True):
                np.testing.assert_array_equal(b,old.loc[held,f"{stage}_{seed}"])
                for split,mask,pred in [("train",~held,a),("outer",held,b)]:
                    data = d.loc[mask,["person","y"]].copy()
                    data["recall"] = 100*(pred==data.y)
                    scores = data.groupby(["person","y"]).recall.mean().reset_index()
                    rows.append(scores.assign(ds=ds,h=h,step=steps//2 if stage=="mid" else steps,
                                              stage=stage,split=split,seed=seed))
    result = pd.concat(rows,ignore_index=True)
    assert not result.duplicated(["person","y","split","stage","h"]).any()
    assert result.groupby(["person","y","split","stage"]).size().unstack("split").eq(
        {"outer":1,"train":3}).all().all()
    print(ds,2*len(d),"predictions matched",flush=True)
    return result


if __name__=="__main__":
    DEST.mkdir(exist_ok=True)
    out = pd.concat([run(ds) for ds in aa.NAMES],ignore_index=True)
    out.to_csv(DEST/"full_replay.csv.gz",index=False)
    print(out.groupby(["ds","stage","split","y"]).recall.mean().groupby(
        ["ds","stage","split"]).mean().unstack(["split","stage"]).round(3))
