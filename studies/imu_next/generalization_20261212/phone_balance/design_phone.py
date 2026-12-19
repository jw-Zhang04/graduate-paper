"""Find dense/sparse matched recording allocations using training metadata alone."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.optimize import Bounds,LinearConstraint,milp

Q=Path(__file__).resolve().parent
P=Q.parent
OLD=P.parent/'partial_choice_20261212'
SEEDS=np.arange(9501,9531)
NAMES=['concentrated','broad','random']
UNITS=['g','native']
CONTEXT=['matched','background']


def frames():
    a=pd.read_csv(P/'archive.csv')
    b=pd.read_csv(OLD/'records.csv').query("part=='dev'").reset_index(drop=True)
    d=pd.concat([a,b],ignore_index=True)
    assert d.groupby('person').fold.nunique().max()==d.groupby('person').platform.nunique().max()==1
    return a,b,d


def incidence(edges,columns):
    return pd.get_dummies(edges.groupby(columns,sort=True).ngroup(),dtype=float).to_numpy().T


def solve(c,upper,constraints):
    out=milp(c,integrality=np.ones(len(c)),bounds=Bounds(0,upper),constraints=constraints,
             options={'mip_rel_gap':0.})
    assert out.success,out.message
    z=np.rint(out.x).astype(int)
    np.testing.assert_allclose(out.x,z,atol=1e-6)
    return z


def select(edges,rng):
    u=incidence(edges,['person'])
    v=incidence(edges,['class_id','platform'])
    category=incidence(edges,['class_id'])
    m=np.vstack([u,v])
    n,e=m.shape
    assert len(category)==15
    # The perturbation over all edges is < 1, hence can only break cardinality ties.
    weights=np.r_[-1-rng.random(e)/(2*e),np.zeros(n)]
    degree=LinearConstraint(np.hstack([m,-3*np.eye(n)]),0,0)
    coverage=LinearConstraint(np.hstack([category,np.zeros((15,n))]),3,np.inf)
    x=solve(weights,np.r_[np.ones(e),m.sum(1)//3],[degree,coverage])[:e]
    count=m@x//3
    assert (m@x==3*count).all() and (category@x>=3).all()
    # Bipartite incidence with integer capacities admits integral degree-constrained selections.
    left=x.copy()
    color=np.full(e,-1,int)
    for i in range(3):
        part=left if i==2 else solve(rng.random(e),left,LinearConstraint(m,count,count))
        assert (m@part==count).all() and np.all(part<=left)
        color[part>0]=i
        left=left-part
    assert left.sum()==0
    return color


def allocate(archive,d,f,rng):
    a=archive[archive.fold!=f]
    triples=np.stack([r for r in a.groupby(['person','class_id']).groups.values() if len(r)==3])
    edges=archive.iloc[triples[:,0]].reset_index(drop=True)
    assert (archive.class_id.to_numpy()[triples]==edges.class_id.to_numpy()[:,None]).all()
    color=select(edges,rng)
    idx=np.flatnonzero(color>=0)
    matrix=np.stack([rng.permutation(triples[j]) for j in idx])
    # Simple random reference. Split separately by label and phone platform.
    rnd=[]
    for loc in edges.iloc[idx].groupby(['class_id','platform']).groups.values():
        rnd.append(rng.permutation(triples[loc].ravel()).reshape(3,-1))
    random=np.hstack(rnd)
    extra=np.setdiff1d(np.flatnonzero(d.fold.to_numpy()!=f),matrix.ravel())
    out=[]
    for i in range(3):
        sub=[triples[color==i].ravel(),matrix[:,i],random[i]]
        # Identical class and platform order, randomized within these cells.
        methods=[]
        for records in sub:
            rows=rng.permutation(records)
            g=archive.iloc[rows]
            order=np.lexsort((g.platform.to_numpy(),g.class_id.to_numpy()))
            methods.append(rows[order])
        out.append(np.stack(methods))
    m=np.stack(out,axis=1)
    for key in ('class_id','platform'):
        values=d[key].to_numpy()[m]
        assert np.all(values==values[0,0])
    assert (np.sort(m.reshape(3,-1),axis=1)==np.sort(matrix.ravel())).all()
    people=d.person.to_numpy()[m[:2]]
    assert np.all(np.sort(people,axis=-1)==np.sort(people[0,0]))
    more=np.concatenate([m,np.broadcast_to(extra,(*m.shape[:2],len(extra)))],axis=2)
    return m,more


def main():
    archive,_,d=frames()
    rng=np.random.default_rng(14450)
    saved={}
    coverage=[]
    for f in range(5):
        blocks=[allocate(archive,d,f,rng) for _ in range(10)]
        for label,arrays in zip(CONTEXT,zip(*blocks)):
            rows=np.concatenate(arrays,axis=1)
            assert (d.fold.to_numpy()[rows]!=f).all()
            saved[f'{label}_{f}']=rows
            for i,j in np.ndindex(rows.shape[:2]):
                x=d.iloc[rows[i,j]]
                assert x.class_id.nunique()==15 and x.index.is_unique
                coverage.append([f,label,NAMES[i],SEEDS[j],len(x),x.person.nunique(),x.class_id.nunique(),
                                 x.groupby(['person','class_id']).ngroups,x.groupby(['class_id','platform']).ngroups])
            print(f,label,rows.shape,flush=True)
    pd.DataFrame(coverage,columns='fold context method seed records people classes pairs class_platform'.split()).to_csv(
        Q/'support.csv',index=False)
    np.savez_compressed(Q/'plan.npz',methods=NAMES,seeds=SEEDS,**saved)


if __name__=='__main__': main()
