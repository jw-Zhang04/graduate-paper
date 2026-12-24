"""Offline only. No training or step-selection script reads this file or its output."""
import numpy as np
import pandas as pd
from matched_fit import HERE, DS, FOLDS, partition, data, teachers, ce, teacher_parts, projected
from inner_fit import tables
from wisdm_reference import align, wisdm_accel


def reference(ds,parts):
    d,raw,_,ev,_ = data(ds)
    meta = tables(ds)[1]
    pd.testing.assert_frame_equal(ev,meta[ev.columns])
    if ds=="WISDM":
        test,acc,_ = wisdm_accel.build()
        pd.testing.assert_frame_equal(test,ev)
        six,ok,_ = align(test,acc)
        assert (~ok).sum()==139
        signal = six[ok]
    else:
        ok = meta.paired_row.values>=0
        ids = meta.paired_row.values[ok]
        signal = raw[ids]
        for col in ("person","y"):
            np.testing.assert_array_equal(ev[col].values[ok],d[col].values[ids])
    if parts is not None:
        pd.testing.assert_frame_equal(partition(ds,d,ev),parts[parts.ds==ds].reset_index(drop=True))
    models = teachers(d,raw)
    x = ce.train.teacher_features(signal)
    val = ev[ok].reset_index(drop=True)
    r = np.zeros((len(val),val.y.nunique()))
    direct = np.zeros_like(r)
    for h in FOLDS:
        take = val.fold.values==h
        t = val[take].reset_index(drop=True)
        for v in FOLDS:
            if h==v:
                continue
            e = ce.train.soften(models[h,v].predict_proba(x[take]).astype("float32")).astype("float32")
            p,_,s,_ = projected(teacher_parts(e,t),t,np.ones(len(t)))
            r[take] += (p-s)/3
            direct[take] += e.astype(float)/3
    assert abs(r.sum(1)).max()<1e-10
    assert pd.DataFrame(r).groupby([val.person,val.y]).mean().abs().values.max()<1e-7
    out = np.full((len(ev),r.shape[1]),np.nan)
    out[ok] = r
    raw_ref = np.full_like(out,np.nan)
    centered = direct - pd.DataFrame(direct).groupby([val.person,val.y]).transform("mean").to_numpy()
    raw_ref[ok] = centered-centered.mean(1,keepdims=True)
    print(ds,ok.sum(),flush=True)
    return out,raw_ref


if __name__ == "__main__":
    parts = pd.read_csv(HERE/"folds.csv")
    refs = {}
    for ds in DS:
        refs[ds],refs[ds+"_direct"] = reference(ds,parts)
    assert sum(np.isfinite(refs[ds][:,0]).sum() for ds in DS)==38091
    np.savez_compressed(HERE/"offline.npz",**refs)
