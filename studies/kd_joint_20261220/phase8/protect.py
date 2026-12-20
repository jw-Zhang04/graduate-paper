"""KL projection preserving the H totals and limiting one preselected competitor per row."""
import numpy as np


def protect(teacher, shared, y, person, rival, donor=None):
    """Use strictly positive, softened probabilities from a single training pool.

    shared holds the per-row true scores and the required group column totals.
    donor is only for the within-group mismatch experiment.
    """
    e,h = (np.asarray(a,dtype=float) for a in (teacher,shared))
    y,u,r = map(np.asarray,(y,person,rival))
    n,k = e.shape
    if not n or k<2 or h.shape!=e.shape or any(a.shape!=(n,) for a in (y,u,r)):
        raise ValueError("One distribution, subject, label and rival per window required")
    if any(a.dtype.kind not in "iu" or a.min()<0 or a.max()>=k for a in (y,r)) or (y==r).any():
        raise ValueError("Each rival must be a distinct, valid class")
    i = np.arange(n)
    if not np.array_equal(e[i,y],h[i,y]) or any(
            not (a>0).all() or not np.allclose(a.sum(1),1,rtol=0,atol=1e-10) for a in (e,h)):
        raise ValueError("Use positive probabilities with matching true-class scores")
    _,first,g = np.unique(np.column_stack([u,y]),axis=0,return_index=True,return_inverse=True)
    if donor is not None:
        if not np.array_equal(np.sort(donor),i) or (donor==i).any() or (g[donor]!=g).any():
            raise ValueError("Donors must form a within-group derangement")
        e = e[donor]
    if k==2:
        return h.copy()
    same = (np.bincount(g,weights=r!=r[first[g]])==0)[g]
    mass = 1-h[i,y]
    cap = h[i,r]
    rest = e.copy()
    rest[i,y] = rest[i,r] = 0.
    bins = (k*g[:,None]+np.arange(k)).ravel()

    def columns(x):
        return np.bincount(bins,weights=x.ravel()).reshape(-1,k)

    # Minimize over each row exactly for fixed column multipliers, then update the dual.
    target = columns(h)
    c = np.ones_like(target)
    for step in range(5000+32):
        a = c[g]
        q = rest*a
        s = q.sum(1)
        b = e[i,r]*a[i,r]
        t = np.where(same,cap,np.minimum(cap,mass*b/(s+b)))
        q *= ((mass-t)/s)[:,None]
        q[i,r] = t
        q[i,y] = h[i,y]
        actual = columns(q)
        err = abs(actual-target).max(1)
        if err.max() < 1e-10:
            return q
        scale = target/actual
        if step>=5000:
            # Only free entries respond to a Newton step in log column multipliers.
            free = q.copy()
            free[i,y] = 0.
            free[i[t==cap],r[t==cap]] = 0.
            for j in np.flatnonzero(err>=1e-10):
                x = free[g==j]
                jac = np.diag(x.sum(0))-x.T@(x/x.sum(1,keepdims=True))
                d = np.linalg.lstsq(jac,target[j]-actual[j],rcond=1e-12)[0]
                scale[j] = np.exp(d/max(1.,abs(d).max()))
        c *= scale
    raise ArithmeticError(f"Capped KL projection: column residual {err.max():.3g} exceeds tolerance")
