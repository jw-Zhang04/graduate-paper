"""Shared target/loss adapter for the 2026-12-29 frozen performance track.
No disk writes, target selection, CUDA setup, or evaluation at import.
"""
from collections import OrderedDict
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))
from validation_20261229 import teachers as vt
from controlled import base, tc, rows, controls
from targets import teacher_parts, balance_mass
from methods import criterion
from candidates import kd_loss

GRIDS = {
    "CE": (0.,), "LS": (.10,.05,.20), "Mass": (0.,),
    "Prior3": (.10,.05,.20), "Prior6": (.10,.05,.20),
    "SFixed3": (.10,.05,.20), "SFixed6": (.10,.05,.20),
    "KD": (.25,.10,.50), "LowKD": (.10,.05,.025), "DKD": (.25,.10,.50),
    "DIST": (2.,.5,.125)}
LENGTHS = (600,1200,2400)
WIDTHS = (1,2)
KL_ARMS = ("KD","LowKD","DKD","DIST")


def probabilities(value, shape):
    p = np.asarray(value)
    if p.ndim not in (2,3) or p.shape[-1] != shape[-1] or p.size != np.prod(shape):
        raise ValueError(("invalid OOF probability layout", p.shape, shape))
    p = p.reshape(shape)
    if not np.isfinite(p).all() or p.min() < 0 or np.abs(p.sum(1,dtype=float)-1).max() > 2e-6:
        raise ValueError("invalid OOF probabilities")
    return p


def generalized_targets(t, ids, e, owner, pairs):
    """Exact terminal-label construction for the supplied, cycle-specific presentations."""
    ids = np.asarray(ids)
    if ids.ndim != 2 or ids.shape[1] != 96 or np.unique(ids).size != len(t):
        raise ValueError("each scheduled input must cover the source pool using batches of 96")
    pairs = tuple(dict.fromkeys(pairs))
    if not pairs:
        return {}
    if any(arm not in GRIDS or val not in GRIDS[arm] or arm in KL_ARMS for arm,val in pairs):
        raise ValueError(pairs)
    k = t.y.nunique()
    shape = (ids.size,k)
    # A neutral template supplies labels/weights, not supervision, for CE/LS.
    first_axis = next(iter(e))
    ref = probabilities(e[first_axis],shape)
    fr,w,one,_ = rows(t,ids,ref)
    y = fr.y.to_numpy()
    out = {}
    for arm,val in pairs:
        if arm == "CE": out[(arm,val)] = one.astype("float32")
        if arm == "LS": out[(arm,val)] = ((1-val)*one+val/k).astype("float32")
    if ("Mass",0.) in pairs:
        p = probabilities(e[6],shape)
        beta = float(np.average((p*(1-one)).sum(1),weights=w))
        out["Mass",0.] = controls(p,one,w,beta)[0]["Mass"]
    structured = [(a,v) for a,v in pairs if a.startswith(("Prior","SFixed"))]
    if structured:
        if len(owner) != len(t):
            raise ValueError("signal-group owner must be per original training window")
        part = fr.assign(person=np.asarray(owner)[ids.ravel()])
        g = part.groupby(["person","y"]).ngroup().to_numpy()
        size = np.bincount(g,w)
        f = (w/size[g]*np.bincount(g)[g])[:,None]
        for axis in (3,6):
            need = [(a,v) for a,v in structured if a.endswith(str(axis))]
            if not need: continue
            p = probabilities(e[axis],shape)
            if p.min() <= 0: raise ValueError("structured targets require positive OOF probabilities")
            rho = tc.total(p*(1-one),y,w)
            rho /= rho.sum(1,keepdims=True)
            if any(a.startswith("SFixed") for a,_ in need):
                _,rivals,odds = teacher_parts(p,part)
            for val in dict.fromkeys(v for _,v in need):
                b0 = val*(1-1/k)
                prior = (1-b0)*one+b0*rho[y]
                if ("Prior"+str(axis),val) in need:
                    out["Prior"+str(axis),val] = prior.astype("float32")
                if ("SFixed"+str(axis),val) in need:
                    b = .5*balance_mass(odds,g,w,2*b0)[:,None]
                    raw = (1-b)*one+b*rivals
                    fixed = tc.project(raw*f,prior*f,part)/f
                    np.testing.assert_allclose((fixed*(1-one)).sum(1),b[:,0],rtol=0,atol=1e-10)
                    q = fixed.astype("float32")
                    err = tc.total(q-prior.astype("float32"),g,w)/size[:,None]
                    if np.abs(err).max() >= 1e-7: raise ArithmeticError("within-group residual mismatch")
                    out["SFixed"+str(axis),val] = q
    for (arm,val),q in out.items():
        if q.min() < 0 or np.abs(q.sum(1,dtype=float)-1).max() >= 2e-7:
            raise ArithmeticError("invalid target simplex")
        budget = (0.1 if arm=="Mass" else val)*(1-1/k)
        if abs(np.average((q*(1-one)).sum(1),weights=w)-budget) >= 1e-7:
            raise ArithmeticError("incorrect wrong-class mass")
    if set(out) != set(pairs): raise AssertionError((out.keys(),pairs))
    return out


def solve_cases(train,t,test,key,seed,n,width,sched,e,owner,cases,*,
                baseline_e=None,baseline_axis=6,on_complete=None):
    """Return {case_name:held_raw_logits}; no held labels, metrics or fitting on queries.
    e: structured-target OOF probabilities T2, keyed 3/6. baseline_e, when supplied,
    uses *native* logits softmaxed at T=2, not a post-hoc calibrated probability.
    DIST recovers native T=1 by square/renormalize; the tree floor matches legacy.
    cases: {result_key:(arm, strength)}. CE/Mass use 0. Callback receives a
    completed group, so a stopped run need not recompute other objective groups.
    """
    if n not in LENGTHS or width not in WIDTHS: raise ValueError((n,width))
    if not cases: return {}
    if any(a not in GRIDS or v not in GRIDS[a] for a,v in cases.values()):
        raise ValueError(cases)
    ids = sched[1][0].detach().cpu().numpy()
    if ids.shape != (n,96): raise ValueError(("bad training cycle",ids.shape,n))
    shape = (ids.size,t.y.nunique())
    groups = OrderedDict()
    for dest,(arm,val) in cases.items():
        # The .10 Classic and .10 LowKD are one physical model if all inputs match.
        group = ("KD" if arm=="LowKD" else arm,val) if arm in KL_ARMS else ("soft",0.)
        groups.setdefault(group,[]).append(dest)
    result = {}
    for (kind,val),names in groups.items():
        if kind=="soft":
            specific = generalized_targets(t,ids,e,owner,[cases[name] for name in names])
            unique = list(specific)
            q = {f"Q{i}":specific[pair] for i,pair in enumerate(unique)}
            back = {name:f"Q{unique.index(cases[name])}" for name in names}
            loss = base.soft_ce
        else:
            native = probabilities((baseline_e if baseline_e is not None else e)[baseline_axis],shape)
            _,_,_,beta = rows(t,ids,native)
            # For LowKD=.025 never use the legacy round(lambda*100) conversion.
            loss = kd_loss(val) if kind=="KD" else criterion(kind,val,beta,n)
            q = {"Q0":np.ascontiguousarray(native,dtype="float32")}
            back = {name:"Q0" for name in names}
        _,z,training_z,_audit = tc.solve(train,t,test,key,seed,n,q,presentations=sched,
                                        width=width,criterion=loss)
        del _,training_z
        part = {name:z[back[name]] for name in names}
        if any(v.shape!=(len(test),shape[1]) or not np.isfinite(v).all() for v in part.values()):
            raise ArithmeticError("held logits are nonfinite or misaligned")
        result.update(part)
        if on_complete is not None: on_complete(part)
    return result