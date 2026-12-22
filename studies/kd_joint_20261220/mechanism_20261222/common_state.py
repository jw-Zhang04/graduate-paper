"""Exact uniform-permutation reference for fixed-network directional derivatives."""
from itertools import permutations, product
import sys
from time import perf_counter
from fit_allocation import setup, batches
from allocation import (OUT, VIEWS, PANELS, SEEDS, steps, balanced, np, pd, torch,
                        streams, ce, appearances, total)
from measure import get_cell
from response import prob


def gram(x):
    # Final dimensions are (b probe or full d, parameters).
    return x @ x.swapaxes(-1,-2)


def uniform(blocks):
    mean, cov = 0., 0.
    for a in blocks:
        m = len(a)
        row, col = a.mean(1,keepdims=True), a.mean(0,keepdims=True)
        center = a-row-col+col.mean(1,keepdims=True)
        mean = mean + row[:,0].sum(0)
        cov = cov + gram(center).sum((0,1))/(m-1)
    return mean, cov+gram(mean)


def self_check():
    rng = np.random.default_rng(9811)
    for sizes in [(3,4),(6,)]:
        blocks = [rng.normal(size=(m,m,2,2,9)) for m in sizes]
        x = [sum(a[np.arange(len(a)),j].sum(0) for a,j in zip(blocks,draw))
             for draw in product(*(permutations(range(m)) for m in sizes))]
        mu, second = uniform(blocks)
        np.testing.assert_allclose(mu,np.mean(x,0),atol=1e-12)
        np.testing.assert_allclose(second,gram(np.array(x)).mean(0),atol=1e-12)
        selfs = [sum(gram(a[np.arange(len(a)),j]).sum(0) for a,j in zip(blocks,draw))
                 for draw in product(*(permutations(range(m)) for m in sizes))]
        np.testing.assert_allclose(self_difference(blocks),selfs[0]-np.mean(selfs,0),atol=1e-12)
        proj = gram(x[0])-gram(x[0]-mu)-gram(mu)
        exact = 0.
        indices = list(product(*(permutations(range(m)) for m in sizes)))
        for k,a in enumerate(blocks):
            m = len(a)
            c = a-a.mean(0,keepdims=True)-a.mean(1,keepdims=True)+a.mean((0,1),keepdims=True)
            proj += m/(m-2)*self_difference([c])
            for i in range(m):
                cond = gram(np.array(x)[[z[k][i]==i for z in indices]]).mean(0)
                exact += (m-1)/m*(cond-second)
        np.testing.assert_allclose(proj,exact,atol=1e-11)


def gradient(net,z,d,keep=False):
    g = torch.autograd.grad(z,tuple(net.parameters()),d,retain_graph=keep)
    return torch.cat([v.flatten() for v in g])


def holdout(net,test,held):
    y = torch.as_tensor(held.y.to_numpy(),device="cuda")
    c = held.groupby("person").person.transform("size").to_numpy()
    w = torch.tensor(1/(c*held.person.nunique()),dtype=test.dtype,device="cuda")
    z = net(test)
    return gradient(net,(torch.nn.functional.cross_entropy(z,y,reduction="none")*w).sum(),
                    None).cpu().numpy().astype(float)


def jacobians(net,views,t,ids,train,g,w,q,h,s,fitted,verify):
    # In eval mode observations are independent. Each recipient needs its m distinct
    # donors only once, even if a balanced ledger includes repeated assignments.
    draws = [name for name in q if name.startswith("R")]
    weights = [w/w.sum()]
    if fitted:
        wt = ce.weights(train.person.to_numpy(),train.y.to_numpy(),train.y.nunique())[ids].reshape(-1,96)
        weights.append((wt/wt.sum(1,keepdims=True)).ravel()/len(wt))
    weights = np.stack(weights)
    p = prob(q["P"])
    blocks, maps, err = [], [], 0.
    for v,fold in t.groupby("fold"):
        groups = list(fold.groupby("person"))
        m = len(groups)
        schedule = balanced(m,len(draws),h,v,s)
        rec = []
        for i,(_,person) in enumerate(groups):
            ix = person.index.to_numpy()
            by = schedule[:,i]
            names = [draws[np.flatnonzero(by==j)[0]] for j in range(m)]
            np.testing.assert_array_equal(q[names[i]][ix],q["V"][ix])
            # The same donor and recipient must always give the same projected labels.
            for key,j in zip(draws,by):
                np.testing.assert_array_equal(q[key][ix],q[names[j]][ix])
            x = views[torch.as_tensor(ix,device="cuda")]
            z = net(x)
            contrasts = []
            for a in names:
                d = prob(q[a][ix])-p[ix]
                b = total(d,g[ix],w[ix])[g[ix]]
                contrasts.append([b,d])
            vec = np.array(contrasts)[:,None] * weights[None,:,None,ix,None]
            direction = torch.tensor(vec.reshape(-1,*z.shape),device="cuda",dtype=z.dtype)
            grads = torch.stack([gradient(net,z,u,keep=True) for u in direction])
            if verify and i==0:
                # Autodiff of the full KD difference cancels the hard term and the prediction term.
                e = torch.tensor(prob(q[names[0]][ix]),device="cuda",dtype=z.dtype)
                f = torch.tensor(p[ix],device="cuda",dtype=z.dtype)
                wt = torch.tensor(weights[0,ix],device="cuda",dtype=z.dtype)
                soft = torch.log_softmax(z/2,1)
                diff = -2*(((f*soft).sum(1)-(e*soft).sum(1))*wt).sum()
                ref = gradient(net, diff, None)
                rel = (ref-grads[1]).norm()/ref.norm()
                err = max(err,rel.item())
                assert err < 1e-3, err
            rec.append(grads.reshape(m,len(weights),2,-1))
            del z, grads
        blocks.append(torch.stack(rec).cpu().numpy().astype(float))
        maps.append(schedule)
    return blocks,maps,err


def self_difference(u):
    # Sum of diagonal person terms, real assignment minus the exact uniform mean.
    return sum(gram(a[np.arange(len(a)),np.arange(len(a))]).sum(0)
               - gram(a).sum((0,1))/len(a) for a in u)


def analyze(blocks,maps,head_dim,test_grad,**tag):
    # Gram matrices for the encoder and classifier add to the full parameter Gram.
    for part,index in (("all",slice(None)),("body",slice(None,-head_dim)),("head",slice(-head_dim,None))):
        u = [a[...,index] for a in blocks]
        mu,eg = uniform(u)
        raw_self = self_difference(u)
        centered = [a-a.mean(0,keepdims=True)-a.mean(1,keepdims=True)+a.mean((0,1),keepdims=True) for a in u]
        centered_self = self_difference(centered)
        additive = sum(len(a)/(len(a)-2)*self_difference([a]) for a in centered)
        v = sum(a[np.arange(len(a)),np.arange(len(a))].sum(0) for a in u)
        additive += gram(v) - gram(v-mu) - gram(mu)
        r = sum(a[np.arange(len(a)),m].sum(1) for a,m in zip(u,maps))
        np.testing.assert_allclose(r.mean(0),mu,atol=1e-12)
        for i,label in enumerate(["equal","batch"][:len(v)]):
            row = dict(**tag,part=part,weight=label)
            for name,val in [("V",gram(v[i])),("R",eg[i]),("latin",gram(r[:,i]).mean(0)),
                             ("add",additive[i]), ("self",raw_self[i]),("cself",centered_self[i]),
                             ("center",gram(v[i])-gram(v[i]-mu[i])-gram(mu[i]))]:
                row.update({name+"_HH":val[0,0], name+"_HD":val[0,1], name+"_DD":val[1,1]})
            row["muH2"],row["muD2"] = np.diag(gram(mu[i]))
            if label=="equal":
                assert row["muH2"]<1e-12, row
            if test_grad is not None:
                row["nll_direction"] = test_grad[index]@(v[i,1]-mu[i,1])
            yield row


def probe(panel):
    start = perf_counter()
    for h,t,held,x,test in batches(panel):
        n = steps(PANELS[panel],h)
        for seed in SEEDS:
            key = f"fold{h}_{seed}"
            output = OUT/panel/(key+".gradient.csv")
            if output.exists() and "add_HH" in pd.read_csv(output,nrows=0):
                continue
            ids,q,_,_,_,_ = get_cell(panel,h,seed)
            present,g,w = appearances(t,ids)
            net, items, _ = streams(x,h,seed,n,t.y.nunique())
            np.testing.assert_array_equal(ids,items[0].flatten().cpu().numpy())
            views = items[1].flatten(0,1)
            net = net.eval().cuda()
            head_dim = sum(a.numel() for a in net.head.parameters())
            rows = []
            for state in ["initial","P"]:
                trained = state=="P"
                test_grad = None
                if trained:
                    path = VIEWS/panel/(key+".pt")
                    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True)["syncPG"])
                    with torch.no_grad():
                        z = torch.cat([net(a) for a in views.split(512)]).cpu().numpy()
                    with np.load(path.with_suffix(".npz")) as f:
                        np.testing.assert_array_equal(z,f["train_syncPG"])
                    test_grad = holdout(net,test,held)
                matrices,maps,err = jacobians(net,views,present,ids,t,g,w,q,h,seed,trained,
                                              h==0 and seed==SEEDS[0])
                rows.extend(analyze(matrices,maps,head_dim,test_grad,panel=panel,h=h,seed=seed,
                                    state=state,grad_error=err))
                del matrices
            frame = pd.DataFrame(rows)
            assert len(frame)==9
            frame.to_csv(output,index=False)
            print(panel,h,seed,"elapsed",round(perf_counter()-start,1),flush=True)


if __name__=="__main__":
    self_check()
    setup()
    with torch.cuda.stream(torch.cuda.Stream()):
        for panel in sys.argv[1:] or PANELS:
            probe(panel)
    torch.cuda.synchronize()
    files = sorted(OUT.glob("*/fold*.gradient.csv"))
    if len(files)==96:
        df = pd.concat([pd.read_csv(a) for a in files])
        key = ["panel","h","seed","state","weight"]
        assert not df.duplicated([*key,"part"]).any() and len(df)==96*9
        values = [a for a in df if a.endswith(("HH","HD","DD","nll_direction"))]
        f = df.set_index([*key,"part"])[values].sort_index()
        np.testing.assert_allclose(f.xs("all",level="part"),f.xs("body",level="part")+f.xs("head",level="part"),
                                   atol=1e-11,rtol=1e-9)
        df.to_csv(OUT/"gradient.csv",index=False)
