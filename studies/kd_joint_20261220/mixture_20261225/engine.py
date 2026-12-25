"""Fixed full passes, matched transforms and Dropout, actual loss shares per epoch."""
from signals import torch, Student, augment, np, pd, base
from check_plan import cases
from fit import ReplayDropout
from scipy.special import log_softmax

PLAN = dict(list(cases())[:3])


def weights(t):
    people = t.groupby(["ds","action"]).person.transform("nunique")
    counts = t.groupby(["ds","person","action"]).action.transform("size")
    out = {}
    for case,q in PLAN.items():
        mass = q.stack().reindex(pd.MultiIndex.from_frame(t[["ds","action"]])).to_numpy()
        w = mass / people / counts
        num = w.groupby([t.ds,t.action]).sum().unstack().loc[q.index]
        np.testing.assert_allclose(num,q,atol=1e-12,rtol=0)
        out[case] = w.to_numpy()
    return out


def present(raw, epochs, key, seed, gyro, draws=None):
    n = len(raw) if draws is None else len(draws)//epochs
    steps = (n+63)//64
    rng = np.random.default_rng([seed,key])
    ids = np.concatenate([rng.permutation(n) for _ in range(epochs)]) if draws is None else draws
    assert len(ids)==n*epochs
    sizes = np.tile([len(a) for a in np.array_split(np.arange(n),steps)], epochs)
    torch.manual_seed(101*seed+key)
    net = Student("motion",5)
    raw = torch.from_numpy(raw.transpose(0,2,1).copy())
    rms = raw[:,:3].square().mean((1,2),keepdim=True).sqrt()
    views, six = [], []
    for group in np.array_split(ids,(len(ids)+2047)//2048):
        x = raw[group]
        state = torch.get_rng_state()
        a = augment(x[:,:3])
        views.append(a/rms[group])
        if gyro:
            torch.set_rng_state(state)
            six.append(torch.cat((a,augment(x[:,3:])),1).transpose(1,2).contiguous())
    data = torch.cat(views)
    mask = net.drop(torch.ones(len(data),net.head.in_features))
    if gyro:
        six = torch.cat(six).numpy()
        np.testing.assert_allclose(six[:,:,:3].transpose(0,2,1)/rms[ids].numpy(),data.numpy(),atol=2e-6)
    return net,ids,sizes,data,mask,six


def fit(stream, query, objectives, verify=False, states=None, checkpoints=None, seen=None):
    # The two graph sizes avoid padding BatchNorm or dropping any window.
    init,ids,sizes,x,drop,_ = stream
    n = len(sizes)
    lr_seq = (0.0003+0.00135*(1+np.cos(np.pi*np.arange(n)/n))).astype("float32")
    net = Student("motion",5).cuda()
    initial = {a:b.cuda() for a,b in init.state_dict().items()}
    mask = torch.empty(64,drop.shape[1],device="cuda")
    net.drop = ReplayDropout(mask)
    lr = torch.tensor(.003,device="cuda")
    opt = torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.01,capturable=True,fused=True)
    assert len(ids)==sum(sizes) and max(sizes)==64
    row = torch.arange(len(ids),device="cuda")
    step = torch.repeat_interleave(torch.arange(n), torch.from_numpy(sizes)).cuda()
    dest = row+64*step-torch.as_tensor(sizes.cumsum()-sizes,device="cuda")[step]

    def pack(v):
        b = torch.zeros((n*64,*v.shape[1:]),device="cuda")
        b.index_copy_(0,dest,torch.as_tensor(v,device="cuda",dtype=torch.float32))
        return b.view(n,64,-1)

    data, masks = pack(x),pack(drop)
    labels = torch.empty(n,64,5,device="cuda")
    coeff = torch.empty(n,64,1,device="cuda")
    rates = torch.tensor(lr_seq,device="cuda")
    pos = torch.zeros(1,dtype=torch.long,device="cuda")
    norms = torch.empty(n,device="cuda")
    if seen is not None:
        online = torch.empty(n,64,5,device="cuda")

    def reset(key):
        net.load_state_dict(initial)
        for state in opt.state.values():
            for vv in state.values():
                vv.zero_()
        pos.zero_()
        q, w = objectives[key]
        labels.copy_(pack(q))
        coeff.copy_(pack(w))

    def update(b):
        def get(a):
            return a.index_select(0,pos)[0,:b]
        opt.zero_grad(set_to_none=True)
        mask.copy_(masks.index_select(0,pos)[0])
        net.drop.mask = mask[:b]
        lr.copy_(rates.index_select(0,pos)[0])
        z = net(get(data).reshape(b,3,100))
        if seen is not None:
            online[:,:b].index_copy_(0,pos,z.detach()[None])
        cost = -(get(labels)*z.log_softmax(1)*get(coeff)).sum()
        cost.backward()
        g = torch.cat([p.grad.flatten() for p in net.parameters()])
        norms.index_copy_(0,pos,g.norm().view(1))
        opt.step()
        pos.add_(1)
        return z,g

    first = next(iter(objectives))
    reset(first)
    stats = {}
    for j in range(4):
        b = int(sizes[j])
        z,g = update(b)
        if j==0 and verify:
            from copy import deepcopy
            # The same initial model can be reused for several paired fits.
            init = deepcopy(init)
            q,w = objectives[first]
            orig = init.drop
            init.drop = ReplayDropout(drop[:b])
            z0 = init(x[:b])
            c = torch.nn.functional.cross_entropy(z0,torch.tensor(q[:b]).float(),reduction="none")
            ref_cost = (torch.tensor(w[:b]).float()*c).sum()
            grad = torch.autograd.grad(ref_cost,tuple(init.parameters()))
            g0 = torch.cat([p.flatten() for p in grad])
            stats = dict(logit_err=(z.detach().cpu()-z0).abs().max().item(),
                         grad_err=((g.cpu()-g0).norm()/g0.norm()).item())
            init.drop = orig
            assert stats["logit_err"]<1e-4 and stats["grad_err"]<1e-3, stats
    graphs = {}
    if verify:
        ref = {a:b.cpu() for a,b in net.state_dict().items()}
    for b in set(sizes):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
            update(int(b))
        graphs[b] = graph
    scores, logs = {}, {}
    for key in objectives:
        reset(key)
        for j,b in enumerate(sizes):
            graphs[b].replay()
            if checkpoints is not None and j+1 in checkpoints:
                checkpoints[j+1][key] = {a:v.cpu() for a,v in net.state_dict().items()}
            if verify and key==first and j==3:
                for a,v in net.state_dict().items():
                    torch.testing.assert_close(v.cpu(),ref[a],rtol=0,atol=0)
        assert pos.item()==net.conv[1].num_batches_tracked.item()==n
        assert all(s["step"].item()==n for s in opt.state.values())
        scores[key] = base.predict(net,query)
        if seen is not None:
            seen[key] = online.view(-1,5)[dest].cpu().numpy()
        if states is not None:
            states[key] = {a:b.cpu() for a,b in net.state_dict().items()}
        grad = norms.cpu().numpy()
        assert np.isfinite(grad).all()
        logs[key] = dict(grad_mean=grad.mean(),grad_max=grad.max(),grad_step=grad.argmax(),**(stats if key==first else {}))
    return scores,logs


def metrics(t, z):
    rows = []
    y = t.action.to_numpy()
    logp = log_softmax(z.astype(float),axis=1)
    pred = z.argmax(1)
    for (ds,p),r in t.groupby(["ds","person"]).indices.items():
        cm = np.bincount(5*y[r]+pred[r],minlength=25).reshape(5,5)
        assert (cm.sum(1)>0).all()
        rows.append(dict(ds=ds,person=p,fold=t.h.iat[r[0]],F1=200*np.mean(cm.diagonal()/(cm.sum(0)+cm.sum(1))),
                         acc=100*cm.trace()/len(r),NLL=-logp[r,y[r]].mean()))
    return pd.DataFrame(rows)
