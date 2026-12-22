"""Split the late P supervision by true training action, conditional on a common P first half."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from time import monotonic
from timing import (DEST,PATHS,JOBS,SAVED,ce,Student,prepare,dataset,replay_inputs,loss,logits,
                    route_gradients,people)
from direction_results import KEY,summarize
import torch
import numpy as np
import pandas as pd

OUT = DEST/"sources"
METRICS = ["F1","stairs_recall","stairs_jog","stairs_walk","walk_recall","jog_recall"]


def run(job):
    h,s = job
    name = f"fold{h}_{s}"
    prev = torch.load(PATHS/(name+".pt"),map_location="cpu",weights_only=True)["Plus_G"]
    to_g = torch.load(SAVED/(name+".pt"),map_location="cpu",weights_only=True)["P_to_G",600]
    x,y,_,w,q,held,ty,tu = dataset(h)
    batches,views,states = replay_inputs(x,h,s,600,5)
    stairs = (y==2)[:,None]
    q["S2"] = torch.where(stairs,q["Plus2"],q["G2"])
    q["O2"] = torch.where(stairs,q["G2"],q["Plus2"])
    assert torch.equal(q["S2"]+q["O2"],q["Plus2"]+q["G2"])
    torch.manual_seed(101*s+h)
    model = Student("motion",5)
    opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.0003)
    rows,saved = [],{}

    def advance(model,opt,lr,tag,first):
        assert lr.last_epoch==first and lr.optimizer is opt
        for j in range(first,first+300):
            opt.zero_grad(set_to_none=True)
            torch.set_rng_state(states[j])
            body,head = loss(tag,model(views[j]),batches[j],y,w,q)
            if head is None:
                body.backward()
            else:
                route_gradients(model,body,head,j==first)
            opt.step()
            lr.step()
        assert torch.isfinite(body)

    start = model,opt,lr
    advance(*start,"Plus_G",0)
    assert all(torch.equal(v,prev[300][k]) for k,v in model.state_dict().items())
    for key,tag in (("G","G2"),("P","Plus_G"),("S","S_G"),("O","O_G")):
        net,stepper,sched = deepcopy(start)
        advance(net,stepper,sched,tag,300)
        if key in ("G","P"):
            ref = to_g if key=="G" else prev[600]
            assert all(torch.equal(v,ref[k]) for k,v in net.state_dict().items())
        else:
            saved[key] = net.state_dict()
        z = logits(net,held)
        pred = z.argmax(1)
        for u,_,f1,*_ in people(z,ty,tu):
            rates = [100.*(pred[(tu==u)&(ty==c)]==k).mean() for c,k in ((2,2),(2,1),(2,0),(0,0),(1,1))]
            rows.append([h,int(u),s,key,f1,*rates])
    torch.save(saved,OUT/(name+".pt"))
    return rows


def score(t):
    m = t.set_index(KEY+["arm"])[METRICS].sort_index()
    g,p,s,o = [m.xs(a,level="arm") for a in "GPSO"]
    prior = pd.read_csv(DEST/"timing_people.csv.gz").query("side=='test' and step==600")
    for a,frame in [("P_to_G",g),("P_to_P",p)]:
        old = prior[prior.arm==a].set_index(KEY).sort_index()
        cols = ["F1","stairs_jog","jog_recall"]
        assert old.index.equals(frame.index)
        np.testing.assert_allclose(frame[cols],old[cols],rtol=0,atol=1e-8)
    ds = {"S-G":s-g,"P-O":p-o,"O-G":o-g,"P-S":p-s,"P-G":p-g,"O-S":o-s,"interaction":(p-o)-(s-g),
          "stairs":((s-g)+(p-o))/2,"others":((o-g)+(p-s))/2}
    np.testing.assert_allclose(ds["stairs"]+ds["others"],p-g,rtol=0,atol=1e-10)
    rows = []
    for name,d in ds.items():
        for row in summarize("WISDM",d.reset_index().assign(ds="WISDM")):
            x = d[row["metric"]]
            rows.append(dict(pair=name,**row,folds_up=(x.groupby("h").mean()>0).sum(),
                             seeds_up=(x.groupby("seed").mean()>0).sum()))
    out = pd.DataFrame(rows)
    t.to_csv(DEST/"source_people.csv.gz",index=False)
    out.to_csv(DEST/"source_contrasts.csv",index=False)
    print(t.groupby("arm")[METRICS].mean().round(4).to_string())
    print(out[out.metric.str.startswith("stairs")].round(4).to_string(index=False))


if __name__=="__main__":
    start = monotonic()
    args,_ = prepare()
    OUT.mkdir(exist_ok=True)
    rows = []
    with ProcessPoolExecutor(6,initializer=ce.init_workers,initargs=args) as pool:
        for j,part in enumerate(pool.map(run,JOBS),1):
            rows.extend(part)
            print(j,"/ 24 checked",round(monotonic()-start),"s",flush=True)
    score(pd.DataFrame(rows,columns=KEY+["arm"]+METRICS))
