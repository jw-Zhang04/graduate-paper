"""Candidate definitions shared between inner and outer fits. See protocol.md."""
from common import np, torch, tc, rows, order, controls, teacher_parts, old, base, projected
from targets import balance_mass, balance_rivals
from scipy.special import expit, logit
from torch.nn import functional as F

# First option = default, used again for the step-only check.
GRID = {
    "CE": (1,), "LS10": (1,), "Raw50": (1,), "Mass": (1,),
    "KD": (.25,.1,.5), "DKD": (.25,.1,.5),
    "DIST": (2,.5,.125), "BT": (1,.25,4),
    "P2": (.5,.25,.1), "Signal": (.5,.25,.1), "Residual": (.5,.25,.1)
}
PROJECTIONS = ("P2","Signal","Residual")
CONFIG = {("CE" if arm=="CE" else f"{arm}_{j}"):(arm,val) for arm,vs in GRID.items() for j,val in enumerate(vs)}


def structured(e, fr, w, owner, lam, check=False):
    """Same P2 group means for all mixing weights. Only change the soft-part budget."""
    parts = teacher_parts(e, fr)
    one, rivals, odds = parts
    k = e.shape[1]
    ls = .9*one+.1/k
    hard = (1-lam)*one
    tgt = .1*(1-1/k)/lam

    def group(frame):
        return frame.groupby(["person","y"]).ngroup().to_numpy()

    def direct(frame, ids):
        m = balance_mass(odds,ids,w,tgt)[:,None]
        q = balance_rivals(one*(1-m)+rivals*m,frame,w)
        return hard+lam*q

    g = group(fr)
    sg = fr.assign(person=owner)
    v = group(sg)
    p, signal = direct(fr,g),direct(sg,v)
    if check and lam==.5:
        np.testing.assert_array_equal(p,projected(parts,fr,w)[0])

    size = np.bincount(g,w)
    factor = (w/size[g]*np.bincount(g)[g])[:,None]
    ref = (signal-hard)/lam
    goal = (tc.total(ref*(1-one),g,w)/size[:,None]).sum(1)
    lo, hi = logit(goal)-odds.max()-1, logit(goal)-odds.min()+1
    for _ in range(48):
        mid = (hi+lo)/2
        below = np.bincount(g,w*expit(odds+mid[g])) < goal*size
        lo[below],hi[~below] = mid[below],mid[~below]
    m = expit(odds+mid[g])[:,None]
    z = one*(1-m)+m*rivals
    residual = hard+lam*tc.project(z*factor,ref*factor,fr)/factor

    out, err = {}, 0.
    for a,x,ix,target in [("P2",p,g,ls),("Signal",signal,v,ls),("Residual",residual,g,signal)]:
        cast = x.astype("float32")
        assert cast.min()>0 and abs(cast.sum(1,dtype=float)-1).max()<2e-7
        delta = tc.total(cast-target,ix,w)/np.bincount(ix,w)[:,None]
        err = max(err,abs(delta).max(),abs(np.average((cast*(1-one)).sum(1),weights=w)-lam*tgt))
        out[a] = cast
    assert err<1e-7
    return out,err


def btkd(target,truth,score,weight,progress):
    top = target.argmax(1)
    valid = top==truth
    col = torch.arange(target.shape[1],device=score.device)
    true = (truth[:,None]==col)
    pair = true | (top[:,None]==col)
    mass = (target*pair).sum(1,keepdim=True)
    # Eq. 4-6, conservative redistribution of exactly the original pair mass.
    repaired = torch.where(pair & (~valid[:,None]),(target+true)*(mass/(1+mass)),target)
    lp = (score/2).log_softmax(1)
    kl = (lp.exp()*(lp-repaired.log())).sum(1)
    def avg(mask):
        w = mask*weight
        return (kl*w).sum()/w.sum().clamp_min(1e-12)
    return (1-progress)*avg(valid)+progress*avg(~valid)


def criterion(arm, val, beta, n):
    if arm in ("KD","DKD"):
        return old.objective(arm+str(round(val*100)),float(np.float32(beta)))
    if arm=="DIST" and val==2:
        return old.objective(arm,beta)
    assert arm in ("DIST","BT")
    def loss(tag,z,i,y,w,q):
        weight = w[i]/w[i].sum()
        hard = (weight*F.cross_entropy(z,y[i],reduction="none")).sum()
        target = q[tag][i]
        if arm=="BT":
            # solve() renumbers presentations contiguously, including the repeated half.
            progress = (i[-1]+1).to(z.dtype)/(n*len(i))
            soft = btkd(target,y[i],z,weight,progress)
        else:
            def relation(a,b):
                a = a-a.mean(1,keepdim=True)
                b = b-b.mean(1,keepdim=True)
                return 1-((a*b).sum(1)/(a.norm(dim=1)*b.norm(dim=1)+1e-8)).mean()
            p = z.softmax(1)
            t = target.square()
            t = t/t.sum(1,keepdim=True)
            soft = relation(p,t)+relation(p.T,t.T)
        return hard+val*soft,None
    return loss


def prepare(t,ids,e,owner,configs,check):
    fr,w,one,beta = rows(t,ids,e)
    plain,lam,err = controls(e,one,w,beta)
    plain["LS10"] = (.9*one+.1/e.shape[1]).astype("float32")
    labels = {c:plain[CONFIG[c][0]] for c in configs if CONFIG[c][0] in plain}
    weights = sorted({CONFIG[c][1] for c in configs if CONFIG[c][0] in PROJECTIONS})
    for v in weights:
        bank,dev = structured(e,fr,w,owner[ids.ravel()],v,check)
        err = max(err,dev)
        for c in configs:
            a,val = CONFIG[c]
            if a in bank and val==v:
                labels[c]=bank[a]
    return labels,beta,lam,err


def fit_cell(train,t,test,key,seed,owner,sched,e,requests,save,check=False):
    """Each request maps a configuration to one or more endpoint lengths."""
    audit = []
    for n in (300,450,600,1200):
        # Only share trajectories whose objectives are identical for both lengths.
        jobs = []
        for c,ns in requests.items():
            a = CONFIG[c][0]
            end = max(ns)
            if a in ("CE","LS10","Raw50","KD","DIST"):
                take = n==end
            elif a=="BT":
                take = n in ns
            else:
                take = n in ns and not (n==600 and end==1200)
            if take:
                jobs.append(c)
        if not jobs:
            continue
        m = min(600,n)
        schedule = (sched[0],[x[:m] for x in sched[1]],sched[2])
        ids = schedule[1][0].cpu().numpy()
        teacher = e[:ids.size]
        labels,beta,lam,err = prepare(t,ids,teacher,owner,jobs,check)
        schedule,ix = tc.extend(schedule,n,key,seed)
        te = order(teacher,ix,m)
        def run(q,loss,verify=False):
            def share(c,step):
                a = CONFIG[c][0]
                return step in requests[c] and step<n and (a in ("CE","LS10","Raw50","KD","DIST") or
                                                          (step==600 and n==1200 and a!="BT"))
            def observe(c,net,step):
                if share(c,step):
                    save(c,step,base.predict(net,test))
            obs = {}
            for c in q:
                for step in requests[c]:
                    if share(c,step):
                        obs[step] = lambda c,net,j=step: observe(c,net,j)
            opts = {} if loss is None else {"criterion":loss}
            _,z,_,testcase = tc.solve(train,t,test,key,seed,n,q,presentations=schedule,
                                      observers=obs,verify=verify,**opts)
            for c,scores in z.items():
                save(c,n,scores)
            audit.append(dict(n=n,configs=" ".join(q),fits=len(q),beta=beta,mass_lam=lam,
                              err=err,verify=testcase.get("matches_eager",False)))
        if labels:
            run({c:order(v,ix,m) for c,v in labels.items()},base.soft_ce)
        for c in jobs:
            a,v = CONFIG[c]
            if a=="CE":
                run({"CE":None},None)
            elif c not in labels:
                run({c:te},criterion(a,v,beta,n),check and n==300 and c=="BT_0")
    return audit
