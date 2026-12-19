"""Balance repeated recordings against actor coverage for a two-session design."""
import numpy as np
import pandas as pd
from fetch import F

K=20
SEEDS=np.arange(9601,9629)
POLICIES=['concentrated','broad','random']
METHODS=POLICIES+['imu_concentrated','imu_broad','permuted']


def rotation(rng,lookup):
    # Each cell below indexes three participants for one class, one trial.
    ids=np.full((3,2,K,2,3),-1,int)
    for pair in rng.permutation(K).reshape(-1,2):
        concentrated=rng.permutation(6).reshape(2,3)
        spread=rng.permutation(6).reshape(2,3)
        for j,c in enumerate(pair):
            for t in range(2):
                random=rng.permutation(6).reshape(2,3)
                for r in range(2):
                    pick=np.stack([concentrated[j^r],spread[j^r^t],random[r]])
                    ids[:,r,c,t]=lookup[pick,c,t]
    assert (ids>=0).all()
    assert (np.sort(ids.reshape(3,-1),axis=1)==np.sort(lookup.ravel())).all()
    return ids.reshape(3,2,-1)


def plan(d):
    assert d.eligible.eq(1).all() and len(d)==600 and d.record.is_unique
    assert set(d.person)==set(range(1,16))
    a=d.sort_values(['person','class_id','trial'])
    source=a.index.to_numpy().reshape(15,K,2)
    actor=d.person.to_numpy()
    assert (actor[source]==np.arange(1,16)[:,None,None]).all()
    assert (d.class_id.to_numpy()[source]==np.arange(K)[None,:,None]).all()
    assert (d.trial.to_numpy()[source]==[1,2]).all()
    rng=np.random.default_rng(14456)
    outer=[]
    for u in range(15):
        other=np.delete(np.arange(15),u)
        # Two independent balanced schedules. Each actor appears three times in seven rounds.
        schedule=np.vstack([np.tile(rng.permutation(other),3).reshape(7,6) for _ in range(2)])
        assert np.all(np.unique(schedule,return_counts=True)[1]==6)
        assert (np.diff(np.sort(schedule,axis=1),axis=1)>0).all()
        rows=np.concatenate([rotation(rng,source[s]) for s in schedule],axis=1)
        assert not np.any(actor[rows]==u+1)
        assert (np.sort(actor[rows[0]],axis=1)==np.sort(actor[rows[1]],axis=1)).all()
        outer.append(rows)
    return np.stack(outer)


def shuffled(d,rows):
    # Permute once per recording inside the selected training users.
    rng=np.random.default_rng(14457)
    actor=d.person.to_numpy()
    out=d.class_id.to_numpy()[rows].copy()
    for a,b in np.ndindex(rows.shape[:2]):
        use=actor[rows[a,b]]
        for user in np.unique(use):
            ix=use==user
            out[a,b,ix]=rng.permutation(out[a,b,ix])
    return out


def main():
    d=pd.read_csv(F/'records.csv')
    rows=plan(d)
    y=shuffled(d,rows[:,1])
    arrays=dict(record=d.record.to_numpy(),policies=POLICIES,rows=rows,shuffled=y,seeds=SEEDS)
    path=F/'assignment.npz'
    if path.exists():
        with np.load(path) as f:
            for key,v in arrays.items(): np.testing.assert_array_equal(f[key],v)
    else: np.savez_compressed(path,**arrays)
    print('Allocation verified',rows.shape)


if __name__=='__main__': main()
