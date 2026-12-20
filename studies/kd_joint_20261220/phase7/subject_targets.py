"""Remove the incentive for fixed subject-by-activity offsets from the extra KD term."""
import numpy as np


def project(q, y, person):
    """KL projection of positive teacher probabilities, within the current training pool.

    q has shape (windows, classes) after temperature scaling. Labels are zero-based.
    Return a new probability matrix for the usual student distillation loss.
    """
    q = np.asarray(q, dtype=np.float64)
    y, person = np.asarray(y), np.asarray(person)
    if q.ndim != 2 or q.shape[1] < 2 or y.shape != (len(q),) or person.shape != y.shape:
        raise ValueError("Expected one label and one subject per teacher row")
    if not np.issubdtype(y.dtype,np.integer) or np.any((y<0)|(y>=q.shape[1])):
        raise ValueError("Labels must be zero-based class indices")
    if not np.all(q>0) or not np.allclose(q.sum(1),1,rtol=0,atol=1e-10):
        raise ValueError("Expected strictly positive probabilities at the training temperature")
    p = q.copy()
    for c in np.unique(y):
        ix = np.flatnonzero(y==c)
        other = np.flatnonzero(np.arange(q.shape[1])!=c)
        block = q[np.ix_(ix,other)]
        mass = block.sum(1,keepdims=True)
        ratio = block.sum(0)/mass.sum()
        _,g = np.unique(person[ix],return_inverse=True)
        n = g.max()+1
        columns = np.bincount(g,weights=mass[:,0])[:,None]*ratio
        sums = np.zeros_like(columns)
        for _ in range(1000):
            sums.fill(0.)
            np.add.at(sums,g,block)
            if np.max(np.abs(sums-columns)) < 1e-12:
                break
            block *= (columns/sums)[g]
            block *= mass/block.sum(1,keepdims=True)
        else:
            raise ArithmeticError(f"Target scaling did not converge for activity {c}")
        p[np.ix_(ix,other)] = block
    return p
