"""Post hoc 300-step crossover. Replay the two halves without resetting AdamW or the LR."""
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from time import monotonic

from fit_direction import (DEST, PATHS, JOBS, TIMES, ce, Student, prepare, dataset, replay_inputs,
                           loss, logits, route_gradients)
from measure import people
import numpy as np
import pandas as pd
import torch

TAGS = {"G":"G2", "P":"Plus_G", "M":"Minus_G"}
READ = (301,350,450,600)
SAVED = DEST/"switch"


def run(job):
    h,s = job
    file = f"fold{h}_{s}.pt"
    old = torch.load(PATHS/file,map_location="cpu",weights_only=True)
    x,y,u,w,q,held,ty,tu = dataset(h)
    batches,views,states = replay_inputs(x,h,s,600,5)
    b = ((q["Plus2"]-q["Minus2"])/2).numpy()
    new,rows = {},[]

    def advance(trio,tag,first,last,control):
        model,opt,lr = trio
        assert lr.optimizer is opt and lr.last_epoch==first-1
        assert opt.param_groups[0]["params"][0] is next(model.parameters())
        for t in range(first,last+1):
            j = t-1
            opt.zero_grad(set_to_none=True)
            torch.set_rng_state(states[j])
            z = model(views[j])
            body,head = loss(tag,z,batches[j],y,w,q)
            if head is None:
                body.backward()
            else:
                route_gradients(model,body,head,j==0)
            opt.step()
            lr.step()
            if control and t in TIMES:
                assert all(torch.equal(p,old[tag][t][k]) for k,p in model.state_dict().items())
            if t in READ:
                assert torch.isfinite(body)
                if t==301 or not control:
                    new[arm,t] = deepcopy(model.state_dict())
                if t==301 and not control:
                    ref = new[a+"_to_"+a,t]
                    for k,p in model.state_dict().items():
                        if k.startswith("head.") or k.endswith(("running_mean","running_var","num_batches_tracked")):
                            assert torch.equal(p,ref[k])
                for side,v,truth,ids,shift in (("train",x,y.numpy(),u,b),("test",held,ty,tu,None)):
                    scores = logits(model,v)
                    pred = scores.argmax(1)
                    for row in people(scores,truth,ids,shift):
                        group = ids==row[0]
                        rates = [100.*(pred[group&(truth==c)]==1).mean() for c in (0,1,2)]
                        rows.append((h,s,side,arm,t,*row,*rates))

    for a,tag in TAGS.items():
        torch.manual_seed(101*s+h)
        model = Student("motion",5)
        opt = torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt,600,eta_min=.0003)
        start = model,opt,lr
        advance(start,tag,1,300,True)
        for end in (("G","P","M") if a=="G" else (a,"G")):
            arm = a+"_to_"+end
            advance(deepcopy(start),TAGS[end],301,600,end==a)
    assert len(new)==19 and len(rows)==48*7*4
    torch.save(new,SAVED/file)
    return rows


if __name__=="__main__":
    start = monotonic()
    args,_ = prepare()
    SAVED.mkdir(exist_ok=True)
    data = []
    with ProcessPoolExecutor(6,initializer=ce.init_workers,initargs=args) as pool:
        for j,rows in enumerate(pool.map(run,JOBS),1):
            data.extend(rows)
            print(j,"/ 24 replayed and switched",round(monotonic()-start),"s",flush=True)
    cols = "h seed side arm step person n F1 recall CE margin response walk_jog jog_recall stairs_jog"
    frame = pd.DataFrame(data,columns=cols.split())
    frame[["person","n"]] = frame[["person","n"]].astype(int)
    assert not frame.duplicated(cols.split()[:6]).any()
    keys = ["h","seed","side","arm","step","person"]
    names = {a+"_to_"+a:b for a,b in TAGS.items()}
    replay = frame[frame.arm.isin(names)&(frame.step>301)].copy()
    replay["arm"] = replay.arm.map(names)
    actual = replay.set_index(keys)
    prior = pd.read_csv(DEST/"people.csv.gz").set_index(keys)
    fields = ["n","F1","CE","margin","response"]
    np.testing.assert_allclose(actual[fields],prior.loc[actual.index,fields],rtol=0,atol=1e-9,equal_nan=True)
    frame.to_csv(DEST/"timing_people.csv.gz",index=False,float_format="%.12g")
    print("Original trajectories and",len(actual),"paired person scores matched.")
