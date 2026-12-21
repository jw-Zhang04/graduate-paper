"""PSD, Song et al., arXiv:2612.19647v1, eqs. 5–12 and appendix B. HAR group definitions below."""
import numpy as np
import torch
from torch.nn import functional as F
from model import augment


def select(gaps):
    scores = np.r_[0.,np.cumsum(gaps)]
    ties = np.flatnonzero(scores>=scores.max()-1e-8)
    return int(min(ties,key=lambda i:(abs(i-2),i)))


def calibrate(net,x,y,q,w,seed):
    params = tuple(net.parameters())
    groups = [tuple(net.conv[i:i+3].parameters()) for i in (0,3,6)]+[tuple(net.head.parameters())]
    assert all(p is t for p,t in zip(params,sum(groups,()),strict=True))
    spans = np.cumsum([0]+[sum(p.numel() for p in group) for group in groups])
    buffers = [(t,t.clone()) for t in net.buffers()]
    samples = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        batches = torch.randperm(len(y))[:32*96].reshape(32,96)
        for i in batches:
            z = net(augment(x[i]))
            weights = w[i]/w[i].sum()
            hard = weights@F.cross_entropy(z,y[i],reduction="none")
            soft = -4*(weights@(q[i]*F.log_softmax(z/2,1)).sum(1))
            gs = [torch.autograd.grad(hard,params,retain_graph=True),torch.autograd.grad(soft,params)]
            samples.append(torch.stack([torch.cat([g.flatten() for g in grad]) for grad in gs]))
            for t,saved in buffers:
                t.copy_(saved)
    signal = torch.stack(samples).numpy().astype(float)
    ratios = []
    for left,right in zip(spans[:-1],spans[1:]):
        a = signal[:,:,left:right]
        u = (a*a).sum(2).mean(0)
        avg = a.mean(0)
        var = ((a-avg)**2).sum(2).mean(0)
        num = (avg*avg).sum(1)
        np.testing.assert_allclose(num+var,u,rtol=1e-10,atol=1e-12)
        ratios.append(np.divide(num,var+1e-12*u,out=np.zeros(2),where=u>0))
    sup,dist = np.array(ratios).T
    gaps = np.log(dist+1e-12)-np.log(sup+1e-12)
    boundary = select(gaps)
    costs = [np.maximum(0,-gaps[:j]).sum()+np.maximum(0,gaps[j:]).sum() for j in range(5)]
    assert costs[boundary]<=min(costs)+1.01e-8
    assert all(torch.equal(t,s) for t,s in buffers) and all(p.grad is None for p in params)
    cut = sum(map(len,groups[:boundary]))
    return cut,dict(boundary=boundary,sup=sup.tolist(),dist=dist.tolist(),gap=gaps.tolist())


def update(net,cut,hard,soft,check):
    params = tuple(net.parameters())
    front = .8*hard+1.2*soft
    back = 1.2*hard+.8*soft
    if check:
        label = torch.autograd.grad(hard,params,retain_graph=True)
        teacher = torch.autograd.grad(soft,params,retain_graph=True)
    for loss,subset in ((front,params[:cut]),(back,params[cut:])):
        if subset:
            grads = torch.autograd.grad(loss,subset,retain_graph=loss is front and cut<len(params))
            for p,g in zip(subset,grads,strict=True):
                p.grad = g
    if check:
        for i,p in enumerate(params):
            a = .8 if i<cut else 1.2
            torch.testing.assert_close(p.grad,a*label[i]+(2-a)*teacher[i],atol=2e-6,rtol=2e-5)
