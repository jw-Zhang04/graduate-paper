"""Train Cap with matched controls. fit_joint replays P2 and checks the stream."""
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[1]/"joint")]
from fit_joint import run, teacher_parts, projected, SOFT
from frontier import frontier
from postmix.audit import DROP
from targets import balance_rivals, total


def labels(e, frame, w, seed, h):
    parts = teacher_parts(e, frame)
    one, rivals, ell = parts
    p2, _, ls, _ = projected(parts, frame, w)
    p = 1 - p2[one > 0]
    m, v, c = np.empty((3,len(p)))
    grouped = frame.groupby(["person","y"])
    g = grouped.ngroup().to_numpy()
    limited = 0
    for ix in grouped.indices.values():
        ix = ix[np.argsort(ell[ix])]
        args = ell[ix], w[ix], p[ix], SOFT
        _, _, m[ix], _, v[ix] = frontier(*args)
        if (v[ix]-p[ix]).max() > DROP:
            limited += 1
            c[ix] = frontier(*args, DROP)[-1]
        else:
            c[ix] = v[ix]
        assert abs(c[ix[-1]]-p[ix[-1]]) < 1e-12
    assert (c-p).max() <= DROP+1e-12
    sizes = np.bincount(g,w)
    rms = lambda q: np.sqrt(np.average(((q-ls)**2).sum(1),weights=w))
    stats = dict(rms_to_ls=rms(p2), limited_count=limited, mean_error=0.)
    q = {}
    for name, x in (("Cap",c),("MV",v),("M",m)):
        target = balance_rivals(one*(1-x[:,None])+rivals*x[:,None],frame,w)
        q[name] = target.astype("float32")
        assert np.max(abs(target[one>0]+x-1)) < 1e-12
        assert q[name].min()>0 and abs(q[name].sum(1,dtype=float)-1).max() < 2e-7
        err = abs(total(q[name]-ls,g,w)/sizes[:,None]).max()
        stats["mean_error"] = max(stats["mean_error"],err)
        stats[name+"_ratio"] = rms(target)/stats["rms_to_ls"]
        if name != "M":
            assert abs(np.bincount(g,w*(x*x-p*p))/sizes).max() < 1e-12
    assert stats["mean_error"] < 1e-7
    q["LS10"] = ls.astype("float32")
    return q,p2,stats


if __name__ == "__main__":
    run(HERE,labels)
