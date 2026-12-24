"""Partition ORIGINAL windows within each teacher and action. Do not change sampling or loss weights."""
import numpy as np

VIRTUAL = ("R1", "R2", "Mass", "Block", "Half", "Signal")


def split_by_signal(x, sizes):
    # Recursively divide along the leading principal axis, keeping the prescribed counts.
    if len(sizes)==1:
        return np.arange(len(x))
    centered = x-x.mean(0)
    axis = np.linalg.eigh(centered.T @ centered)[1][:,-1]
    if axis[np.abs(axis).argmax()]<0:
        axis = -axis
    order = np.argsort(centered@axis,kind="stable")
    left = len(sizes)//2
    at = sizes[:left].sum()
    i,j = order[:at],order[at:]
    return np.r_[i[split_by_signal(x[i],sizes[:left])], j[split_by_signal(x[j],sizes[left:])]]


def groups(t, features, dataset):
    real = t.person.to_numpy()
    out = {a:real.copy() for a in ("R1","R2","Block","Half","Signal","Rename")}
    keys = [k for k in ("file","trial","name","start","window") if k in t]
    for (fold,y),idx in t.groupby(["fold","y"]).indices.items():
        owners,sizes = np.unique(real[idx],return_counts=True)
        def rng(j):
            return np.random.default_rng([20261224, 9, dataset, fold, y, j])
        slots = np.repeat(owners,sizes)
        for j,a in enumerate(["R1","R2"]):
            out[a][idx] = rng(j).permutation(slots)
        order = t.iloc[idx].sort_values(["person",*keys]).index.to_numpy()
        np.testing.assert_array_equal(real[order],slots)
        by_person = np.split(order,sizes.cumsum()[:-1])
        blocks = [piece for ids in by_person for piece in np.array_split(ids,4)]
        joined = np.concatenate([blocks[i] for i in rng(2).permutation(len(blocks))])
        out["Block"][joined] = slots
        half = rng(3)
        subset = np.concatenate([half.permutation(ids)[:len(ids)//2] for ids in by_person])
        out["Half"][subset] = half.permutation(real[subset])
        x = features[idx].astype(float)
        x = (x-x.mean(0))/np.maximum(x.std(0),1e-10)
        perm = rng(4).permutation(len(sizes))
        ix = split_by_signal(x,sizes[perm])
        out["Signal"][idx[ix]] = np.repeat(owners[perm],sizes[perm])
        out["Rename"][order] = np.repeat(np.roll(owners,1+y%(len(owners)-1)),sizes)
        for a,v in out.items():
            if a!="Rename":
                np.testing.assert_array_equal(np.sort(v[idx]),slots)
    return out


def mass_groups(t, weight, dataset, h, seed):
    real = t.person.to_numpy()
    result = real.copy()
    rng = np.random.default_rng([20261224,10,dataset,h,seed])
    for idx in t.groupby(["fold","y"]).indices.values():
        owners,g = np.unique(real[idx],return_inverse=True)
        target = np.bincount(g,weights=weight[idx])
        load = np.zeros(len(owners))
        mix = rng.permutation(idx)
        priorities = rng.permutation(len(owners))
        for i in mix[np.argsort(-weight[mix],kind="stable")]:
            j = priorities[(load/target)[priorities].argmin()]
            load[j] += weight[i]
            result[i] = owners[j]
        assert (load>0).all()
    return result


def purity(t,weights,owner):
    """How much more often than chance do two windows in one group share a real person?"""
    real = t.person.values
    extra = ceiling = 0.
    for idx in t.groupby(["fold","y"]).indices.values():
        _,i = np.unique(real[idx],return_inverse=True)
        _,j = np.unique(owner[idx],return_inverse=True)
        k = i.max()+1
        mat = np.bincount(i*k+j,weights=weights[idx],minlength=k*k).reshape(k,k)
        assert mat.sum(0).min()>0
        baseline = np.square(mat.sum(1)).sum()/mat.sum()
        extra += (np.square(mat)/mat.sum(0)).sum()-baseline
        ceiling += mat.sum()-baseline
    return extra/ceiling
