"""Regression for nearly disjoint rows in the P and Q projections (review R12)."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"phase7"),str(ROOT/"phase8")]
from subject_targets import project
from protect import protect


def check():
    e = np.array([[.6,.39997,.00003],[.6,.00003,.39997],
                  [.6,.20001,.19999],[.6,.20001,.19999]])
    h = np.tile(e.mean(0),(4,1))
    y,u,r = [0]*4,[0,0,1,1],[2,1,2,1]
    p = project(e,y,u)
    q = protect(e,h,y,u,r)
    for arm,x,tol in [("P",p,1e-12),("Q",q,1e-10)]:
        assert (x>0).all()
        np.testing.assert_array_equal(x[:,0],e[:,0])
        np.testing.assert_allclose(x.sum(1),1.,atol=1e-14,rtol=0)
        err = abs((x-h).reshape(2,2,3).sum(1)).max()
        assert err<tol
        print(arm,"max column error",err)
    shift = np.log(p[:,1:]/e[:,1:])
    np.testing.assert_allclose(np.diff(shift,axis=1)[::2],np.diff(shift,axis=1)[1::2],atol=1e-11)
    # P itself is feasible for these caps, so Q must agree with P.
    assert (p[np.arange(4),r] <= h[np.arange(4),r]+1e-12).all()
    np.testing.assert_allclose(q,p,atol=1e-10,rtol=0)

    # An additional always-capped column leaves the same two free columns scaled by 3/4.
    def pad(x):
        return np.column_stack((x[:,0],.75*x[:,1:],np.full(4,.1)))
    np.testing.assert_allclose(protect(pad(e),pad(h),y,u,[3]*4),pad(p),atol=1e-10,rtol=0)


if __name__=="__main__":
    check()
