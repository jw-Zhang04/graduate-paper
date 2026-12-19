"""Replay KD exactly. Change only the current first minibatch objective given AdamW's history."""
import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F
from partitions import GRID, SEEDS
from regroup import OUT, SCHEMES, read_corrected
from students import configure, seed_all, Model, path_for, fold_data, loss_terms, margin
from source_audit import DATA

STEPS=(1,6,11,16,21,30)


def vec(params):
    return torch.cat([p.detach().reshape(-1) for p in params]).double()


def proposal(opt,params,step):
    """One deterministic AdamW update in double precision. First and second moments stay fixed."""
    (group,)=opt.param_groups
    b1,b2=group["betas"]
    rate,decay,eps=group["lr"],group["weight_decay"],group["eps"]
    base=vec(params)
    if step>1:
        assert all(int(opt.state[p]["step"].item())==step-1 for p in params)
        m=vec([opt.state[p]["exp_avg"] for p in params])
        v=vec([opt.state[p]["exp_avg_sq"] for p in params])
    else:
        assert not opt.state
        m=v=torch.zeros_like(base)
    def change(g):
        mu=(b1*m+(1-b1)*g)/(1-b1**step)
        second=(b2*v+(1-b2)*g.square())/(1-b2**step)
        return -rate*(decay*base+mu/(second.sqrt()+eps))
    return base,change


def measure(g):
    exact=g["kd"]
    low=g["high"]-exact  # high is kept exact: only low is replaced
    high=g["low"]-exact
    both=g["mean"]-exact
    lo,hi=low.square().sum(),high.square().sum()
    return dict(ce_cosine=float(F.cosine_similarity(exact,g["ce"],dim=0)),
                ce_relative=float((g["ce"]-exact).norm()/exact.norm()),
                mean_relative=float(both.norm()/exact.norm()),
                mean_cosine=float(F.cosine_similarity(exact,g["mean"],dim=0)),
                low_energy=float(lo),high_energy=float(hi),mean_energy=float(both.square().sum()),
                kd_energy=float(exact.square().sum()),ce_energy=float((g["ce"]-exact).square().sum()),
                residual_energy=float((both-low-high).square().sum()))


def probe(logits,y,params,soft,opt,step):
    terminal=logits.detach().double().softmax(1)
    p=(logits.detach().double()/2).softmax(1)
    truth=F.one_hot(y,2).double()
    gradients,output={},{}
    base,change=proposal(opt,params,step)
    objective=None
    for tag in ("ce","mean","high","low","kd"):
        q=soft[tag]
        loss=loss_terms(logits,y,"ce" if tag=="ce" else "kd_ce",q)[0]
        derivative=(terminal-truth) if q is None else .5*(terminal-truth)+p-(q.double()/2).softmax(1)
        output[tag]=derivative/len(y)
        h,*g=torch.autograd.grad(loss,(logits,*params),retain_graph=True)
        assert (h.double()-output[tag]).abs().max().item()<1.e-7
        gradients[tag]=vec(g)
        if tag=="kd":
            objective=loss
    objective.backward()
    assert torch.equal(vec([p.grad for p in params]),gradients["kd"])
    updates={tag:change(z) for tag,z in gradients.items()}
    opt.step()
    actual=vec(params)-base
    error=float((updates["kd"]-actual).abs().max())
    assert error<2.e-6,error
    result=[]
    for space,x in (("logit",output),("gradient",gradients),("step",updates)):
        result.append(dict(space=space,step_error=error,**measure({k:v.ravel() for k,v in x.items()})))
    return result


def replay(s,f,seed,data):
    seed_all(seed)
    net=Model(8).to(device="cuda",memory_format=torch.channels_last_3d)
    params=list(net.parameters())
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.0001)
    x,y,h=data["x"],data["y"],data["hints"]
    folder=path_for("primary",s,f,seed,"kd",seed)
    states=torch.load(folder/"states.pt",weights_only=True,map_location="cpu")
    with np.load(folder/"outputs.npz") as a:
        np.testing.assert_array_equal(a["tr"],data["tr"])
        trace=a["trace"]
    step=0
    rows=[]
    history=[]
    random=np.random.default_rng(seed+10000)
    for e in range(1,31):
        net.train()
        order=torch.from_numpy(random.permutation(len(y))).cuda()
        flips=torch.from_numpy(random.random(len(y))<.5).cuda()
        for j,ix in enumerate(order.split(32)):
            step+=1
            mask=flips[ix]
            batch=x[ix]
            batch=torch.where(mask[:,None,None,None,None],batch.flip([3]),batch)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=net(batch).float()
            history.append(logits.detach())
            if j==0 and e in STEPS:
                hints={k:h[k][ix,mask.long()] for k in ("kd","low","high","mean")}
                info=probe(logits,y[ix],params,dict(ce=None,**hints),opt,step)
                rows.extend(dict(scheme=s,fold=f,seed=seed,epoch=e,step=step,**r) for r in info)
            else:
                loss=loss_terms(logits,y[ix],"kd_ce",h["kd"][ix,mask.long()])[0]
                loss.backward()
                opt.step()
        if e in GRID:
            now=net.state_dict()
            assert all(torch.equal(now[k].cpu(),ref) for k,ref in states[e].items()),(s,f,seed,e)
    np.testing.assert_array_equal(margin(torch.cat(history)).reshape(30,-1),trace)
    return rows


def summarize(frame):
    summaries=[]
    for (e,space),x in frame.groupby(["epoch","space"]):
        lo,hi=x.low_energy.sum(),x.high_energy.sum()
        summaries.append(dict(epoch=e,space=space,n=len(x),mean_ce_cosine=x.ce_cosine.mean(),
            mean_target_cosine=x.mean_cosine.mean(),low_fraction=lo/(lo+hi),
            combined_over_parts=x.mean_energy.sum()/(lo+hi),
            relative_mean_rms=np.sqrt(x.mean_energy.sum()/x.kd_energy.sum()),
            relative_ce_rms=np.sqrt(x.ce_energy.sum()/x.kd_energy.sum()),
            relative_residual_rms=np.sqrt(x.residual_energy.sum()/x.mean_energy.sum()),
            step_max_error=x.step_error.max()))
    return pd.DataFrame(summaries)


def main():
    configure()
    d,table=read_corrected()
    hints=pd.read_csv(OUT/"hints.csv.gz",float_precision="round_trip")
    pixels=np.load(DATA/"rlvs_full_rgb.npy",mmap_mode="r")
    rows=[]
    for s in SCHEMES:
        for f in range(4):
            data=fold_data(d,table,hints,pixels,s,f)
            for seed in SEEDS[:3]:
                rows.extend(replay(s,f,seed,data))
            print("replayed",s,f,len(rows)//3,flush=True)
    frame=pd.DataFrame(rows)
    assert len(frame)==60*len(STEPS)*3
    frame.to_csv(OUT/"step_probes.csv",index=False)
    means=summarize(frame)
    means.to_csv(OUT/"step_means.csv",index=False)
    print(means.round(5).to_string(index=False))


if __name__=="__main__":
    main()
