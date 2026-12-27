"""Small loss and projection checks. No fitting and no test selection."""
from common import torch, np, pd, old, tc
from methods import criterion, btkd, structured, F


def check_objectives(k):
    old.check_losses(k)
    gen = torch.Generator().manual_seed(20261227)
    target = torch.randn(24,k,generator=gen,dtype=torch.double).softmax(1)
    z = torch.randn(24,k,generator=gen,dtype=torch.double,requires_grad=True)
    y = torch.arange(24)%k
    i = torch.arange(len(y))
    w = torch.arange(1,len(y)+1,dtype=torch.double)
    ce = (F.cross_entropy(z,y,reduction="none")*w).sum()/w.sum()
    der = lambda a:torch.autograd.grad(a,z,retain_graph=True)[0]
    full = old.objective("DIST",1)("x",z,i,y,w,{"x":target})[0]
    for v in (.125,.5):
        a = criterion("DIST",v,1,2)("x",z,i,y,w,{"x":target})[0]
        torch.testing.assert_close(der(a),der(ce+(full-ce)*(v/2)))
    for truth in [y,target.argmax(1),(target.argmax(1)+1)%k]:
        ref = target.clone()
        good = target.argmax(1)==truth
        for j in torch.where(~good)[0]:
            yj = truth[j].item()
            km = int(target[j].argmax())
            m = ref[j,[yj,km]].sum()
            u = ref[j,[yj,km]]+torch.tensor([1.,0.])
            ref[j,[yj,km]] = u*m/u.sum()
            assert ref[j,yj]>ref[j,km]
        torch.testing.assert_close(ref.sum(1),torch.ones(len(y),dtype=ref.dtype))
        p = (z/2).softmax(1)
        kl = torch.distributions.kl_divergence(torch.distributions.Categorical(p),
                                               torch.distributions.Categorical(ref))
        def avg(mask):
            return (w[mask]*kl[mask]).sum()/w[mask].sum() if mask.any() else 0
        for progress in (0.,.25,1.):
            cost = btkd(target,truth,z,w,progress)
            alt = (1-progress)*avg(good)+progress*avg(~good)
            torch.testing.assert_close(cost,alt)
            torch.testing.assert_close(der(cost),der(alt))
    b = criterion("BT",1,1,4)("x",z,i,y,w,{"x":target})[0]
    torch.testing.assert_close(b,ce+btkd(target,y,z,w,.25))


def check_means(k):
    rng = np.random.default_rng(11+k)
    n = k*96
    person = np.repeat(np.arange(8),n//8)
    y = np.arange(n)%k
    t = pd.DataFrame(dict(person=person,fold=person//4,y=y))
    e = rng.dirichlet(np.ones(k)*3,size=n).astype("float32")
    ids = np.arange(n).reshape(-1,96)
    w = rng.uniform(.1,1,n)
    perm = person.copy()
    for block in t.groupby(["fold","y"]).indices.values():
        perm[block]=rng.permutation(person[block])
    for mix in (.1,.25,.5):
        q,err = structured(e,t,w,perm,mix,True)
        assert err<1e-7
        for arm,groups in (("P2",person),("Signal",perm),("Residual",person)):
            soft = (q[arm].astype(float)-(1-mix)*np.eye(k)[y])/mix
            truth = np.arange(n),y
            assert (soft>0).all()
            soft[truth] = 0.
            orig = e.astype(float)
            non = orig.copy()
            non[truth] = 0.
            diff = np.log(soft.sum(1)/non.sum(1))-np.log(
                ((q[arm][truth].astype(float)-(1-mix))/mix)/orig[truth])
            for ix in t.groupby([groups,"y"]).indices.values():
                assert np.ptp(diff[ix])<3e-5
    oldq,_,p,s,_ = tc.cross(t,ids,e,perm,None,w=w)
    for v,prev in (("P2",p),("Signal",s),("Residual",oldq["Residual"])):
        np.testing.assert_array_equal(q[v],prev.astype("float32"))


if __name__=="__main__":
    torch.set_num_threads(1)
    for k in (5,6):
        check_objectives(k)
        check_means(k)
        print(k,"classes: passed")
