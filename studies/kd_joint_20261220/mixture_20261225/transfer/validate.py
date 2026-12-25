"""Select steps from source folds only. Every held person contributes once per outer split."""
from itertools import combinations
from source_fit import (OUT, RUN, SOURCES, INNER, STEPS, ARMS, CACHE, inputs,
                   torch, base, np, pd)
from signals import Student
from scipy.special import log_softmax


def group(t):
    key = ["ds","person"]
    g = t.groupby(key,sort=True).ngroup().to_numpy()
    people = t.groupby(key,sort=True).h.first().reset_index()
    y = t.action.to_numpy()
    counts = np.bincount(g*5+y,minlength=len(people)*5).reshape(-1,5)
    assert counts.min()>0
    return people,g,y,counts


def score(index,z,anchor=None):
    people,g,y,counts = index
    pred = z.argmax(1)
    cm = np.bincount(g*25+y*5+pred,minlength=len(people)*25).reshape(-1,5,5)
    loss = -log_softmax(z.astype(float),axis=1)[np.arange(len(z)),y]
    r = people.copy()
    for metric,a in (("F1",cm),("balanced",cm/counts[:,:,None])):
        r[metric] = (200*a.diagonal(axis1=1,axis2=2)/(a.sum(1)+a.sum(2))).mean(1)
    r["NLL"] = np.bincount(g,loss)/counts.sum(1)
    r["balanced_NLL"] = np.bincount(g,loss/counts[g,y])/5
    if anchor is not None:
        ok = pred==y
        r["fix"] = 100*np.bincount(g,ok & ~anchor)/counts.sum(1)
        r["harm"] = 100*np.bincount(g,~ok & anchor)/counts.sum(1)
        r["acc"] = 100*cm.trace(axis1=1,axis2=2)/counts.sum(1)
        for j,act in enumerate(("walk","run","sit","stand","stairs")):
            r[act] = 200*cm[:,j,j]/(cm[:,j,:].sum(1)+cm[:,:,j].sum(1))
    return r


def forward(net,x,state):
    net.load_state_dict(state)
    return torch.cat([net(b) for b in x.split(4096)]).cpu().numpy()


@torch.inference_mode()
def curves():
    t,raw,ev,query = inputs(CACHE)
    net = Student("motion",5).eval().cuda()
    rows = []
    for policy,src in SOURCES.items():
        for a,b in combinations(range(4),2):
            train = (t.ds.isin(src)&t.h.isin([a,b])).to_numpy()
            valid = (ev.ds.isin(src)&~ev.h.isin([a,b])).to_numpy()
            tr,va = group(t[train]),group(ev[valid])
            x = torch.tensor(raw[train,:,:3])
            x = (x/x.square().mean((1,2),keepdim=True).sqrt()).transpose(1,2)
            batch = torch.cat([x,query[valid]]).cuda()
            for seed in INNER:
                tag = f"{policy}_{a}{b}_{seed}"
                states = torch.load(RUN/(tag+".pt"),weights_only=True)
                for step in STEPS:
                    for k in ARMS:
                        z = forward(net,batch,states[step][k])
                        s = pd.concat([score(tr,z[:len(x)]).assign(split="fit"),
                                       score(va,z[len(x):]).assign(split="val")])
                        rows.append(s.assign(policy=policy,a=a,b=b,seed=seed,step=step,arm=k))
            print(policy,a,b,flush=True)
    data = pd.concat(rows,ignore_index=True)
    assert np.isfinite(data.balanced_NLL).all()
    data.to_csv(OUT/"curves.csv.gz",index=False)
    return data


def select(data):
    val = data.query("split=='val'").copy()
    val["outer"] = 6-val.a-val.b-val.h
    assert val[["a","b","h","outer"]].nunique(axis=1).eq(4).all()
    assert not val.duplicated(["policy","outer","ds","person","seed","step","arm"]).any()
    keys = ["policy","outer","arm"]
    v = val.groupby(keys+["step","ds"]).balanced.mean().groupby(keys+["step"]).mean().unstack()
    assert len(v)==len(SOURCES)*4*len(ARMS) and not v.isna().any().any()
    v["selected"] = v.ge(v.max(axis=1)-.10,axis=0).idxmax(axis=1)
    v.to_csv(OUT/"steps.csv")
    print(v.selected.unstack())
    return v


if __name__=="__main__":
    base.setup()
    select(curves())
